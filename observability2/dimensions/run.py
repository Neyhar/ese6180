"""Run the matched cyclic plants in dimensions 2, 4, 8, 16 and 32."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import ALPHA, GAIN, RATE, RHO, certificate, local_rate, plt

DIMENSIONS = (2, 4, 8, 16, 32)
HISTORIES = (2, 8, 11, 34)
H_MAX, ELL_MAX, STEPS = 36, 56, 200
SEEDS = range(618, 658)
PULSE = .02
COUPLING = np.sqrt(.1)


def plant(x, u, nonlinear):
    shifted = np.roll(x, -1, axis=-1)
    if nonlinear:
        shifted[..., -1] = np.sin(np.sqrt(10) * x[..., 0]) / np.sqrt(10)
    result = .5 * x + COUPLING * shifted
    result[..., -1] += u
    return result


def reconstruct(first, second):
    hidden = (second[..., -1:] - .5 * first[..., -1:]) / COUPLING
    return np.concatenate((first, hidden), axis=-1)


def stability_grid(n):
    """Positive periodic return gain, evaluated at unit boundary rate."""
    a = .5 * np.eye(n) + COUPLING * np.roll(np.eye(n), -1, axis=1).T
    powers = [np.eye(n)]
    for _ in range(H_MAX + ELL_MAX):
        powers.append(a @ powers[-1])
    margins = {}
    for ell in range(1, ELL_MAX + 1):
        # At a periodic solution, the state at the stale phase is the
        # response to the same cyclic sequence of ell actions every period.
        response = np.linalg.solve(np.eye(n) - powers[ell],
                                   np.column_stack([p[:, -1] for p in powers[ell-1::-1]]))
        for h in range(2, H_MAX + 1):
            phase = (1 - h) % ell
            policy = np.array([GAIN * powers[h-1+(phase+j) % ell][-1] for j in range(ell)])
            radius = max(abs(np.linalg.eigvals(response @ policy)))
            margins[h, ell] = radius
            if n == 2 and (radius < 1) != (local_rate(h, ell) < 1):
                raise RuntimeError(f"Two-state boundary test differs at {(h, ell)}")
    return margins


def expert_data(n, nonlinear):
    normals = np.array([np.random.default_rng(seed).normal(size=n) for seed in SEEDS])
    # Reuse the original two states at the ends of every chain.
    initial = np.column_stack((normals[:, 0] / np.sqrt(10),
                               normals[:, 2:] / np.sqrt(10), normals[:, 1]))
    expert = np.empty((H_MAX + STEPS, len(SEEDS), n))
    expert[0] = initial
    for t in range(len(expert)-1):
        warmup = .4 * np.cos(t / 5 + normals[:, 0]) if t < H_MAX-1 else 0.
        expert[t+1] = plant(expert[t], -.2 * expert[t, :, -1] + warmup, nonlinear)
    return expert


def rollout(expert, h, ell, nonlinear, *, pulse=PULSE):
    start = H_MAX - 1
    paths = np.empty((len(expert), 3, *expert.shape[1:]))
    paths[:start+1] = expert[:start+1, None]
    paths[:, 2] = expert
    demonstration = np.zeros(len(SEEDS))
    for t in range(start, start+STEPS, ell):
        stale = t-h+1
        simulated = reconstruct(paths[stale, ..., :-1], paths[stale+1, ..., :-1])
        np.testing.assert_allclose(simulated, paths[stale], rtol=1e-12, atol=1e-12)
        for _ in range(h-1):
            simulated = plant(simulated, 0., nonlinear)
        for s in range(t, min(t+ell, start+STEPS)):
            action = GAIN * simulated[..., -1]
            demonstration += abs(-.2 * expert[s, :, -1] - action[2])
            if s == start:
                action[1] += pulse
            paths[s+1, :2] = plant(paths[s, :2], action[:2], nonlinear)
            simulated = plant(simulated, 0., nonlinear)
    nominal, perturbed, reference = np.moveaxis(paths[start+1:], 1, 0)
    error = np.linalg.norm(perturbed - nominal, axis=-1)
    # The new family reports its vector sensor error. For n=2 this is the
    # original scalar output error divided by sqrt(10).
    trajectory = np.linalg.norm(nominal[..., :-1] - reference[..., :-1], axis=-1).sum(axis=0)
    return error, demonstration, trajectory


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def figures(output, summary, thresholds, profiles):
    styles = dict(zip(DIMENSIONS, ("#2878b5", "#d67a17", "#268a64", "#8c4d9e", "#a44343")))
    for name, fixed in (("history", 1), ("execution", 8)):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
        for ax, model in zip(axes, ("linear", "nonlinear")):
            for n, color in styles.items():
                rows = [r for r in summary if r["n"] == n and r["model"] == model
                        and (r["ell"] == fixed if name == "history" else r["h"] == fixed)]
                x = [r["h" if name == "history" else "ell"] for r in rows]
                y = [r["mean_pair_mse"] for r in rows]
                ax.plot(x, y, ".-", color=color, label=f"n={n}")
                bad = [i for i, r in enumerate(rows) if not r["stable"]]
                ax.scatter([x[i] for i in bad], [y[i] for i in bad], marker="x", s=16, color="#333333")
            ax.set(title=model.capitalize(), yscale="log", ylabel="Mean squared paired state error",
                   xlabel="Observations" if name == "history" else "Actions executed before replanning")
            ax.grid(alpha=.2)
        axes[0].legend(ncol=2, fontsize=8)
        fig.suptitle("One-action execution" if name == "history" else "Execution length at h=8")
        save(fig, output, f"overview_{name}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    for n, color in styles.items():
        rows = [r for r in thresholds if r["n"] == n]
        axes[0].step([r["h"] for r in rows], [r["shortest_stable"] for r in rows],
                     where="mid", color=color, label=f"n={n}")
    axes[0].step([r["h"] for r in rows], [r["shortest_certified"] for r in rows],
                 where="mid", color="black", linestyle="--", label="Theorem")
    axes[0].set(xlabel="Observations", ylabel="Shortest execution length", title="Stability and certification")
    axes[0].legend(ncol=2, fontsize=8)
    for i, (h, ell) in enumerate(((2, 50), (34, 1))):
        rows = [r for r in profiles if r["h"] == h and r["ell"] == ell]
        error = np.array([r["max_pair_error"] for r in rows]).reshape(-1, STEPS).max(axis=0)
        times = np.arange(1, STEPS+1)
        color = ("#2878b5", "#d67a17")[i]
        axes[1].semilogy(times, np.where(error > 0, error, np.nan), color=color, label=f"({h}, {ell}) measured")
        axes[1].semilogy(times, [r["bound"] for r in rows[:STEPS]], "--", color=color,
                        label=f"({h}, {ell}) bound")
    axes[1].set(xlabel="Steps after pulse", ylabel="Paired state error",
                title="Maximum across dimensions, models and pairs")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    save(fig, output, "stability_and_bound")


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=160)
    plt.close(fig)


def main():
    output = Path(__file__).parent / "results"
    output.mkdir(exist_ok=True)
    grid = sorted({(h, 1) for h in range(2, H_MAX+1)}
                  | {(h, ell) for h in HISTORIES for ell in range(1, ELL_MAX+1)})
    thresholds, summary, profiles, episodes = [], [], [], []
    for n in DIMENSIONS:
        margins = stability_grid(n)
        for h in range(2, H_MAX+1):
            thresholds.append(dict(n=n, h=h, shortest_stable=next(
                ell for ell in range(1, ELL_MAX+1) if margins[h, ell] < 1),
                shortest_certified=next(ell for ell in range(1, ELL_MAX+1) if certificate(h, ell)[0] < 1)))
        for nonlinear in (False, True):
            model = "nonlinear" if nonlinear else "linear"
            expert = expert_data(n, nonlinear)
            for h, ell in grid:
                gain, constant = certificate(h, ell)
                error, demo, trajectory = rollout(expert, h, ell, nonlinear)
                bound = constant * PULSE * RATE ** np.arange(STEPS)
                imitation_bound = constant / (1-RATE) * demo
                if not np.isfinite(error).all():
                    raise RuntimeError(f"Nonfinite response at {n}, {model}, {h}, {ell}")
                if gain < 1 and (np.any(error > bound[:, None]+1e-12)
                                 or np.any(trajectory > imitation_bound+1e-12)):
                    raise RuntimeError(f"Bound violation at {n}, {model}, {h}, {ell}")
                mse = np.mean(error**2, axis=0)
                ratio = (error / bound[:, None]).max(axis=0)
                summary.append(dict(n=n, model=model, h=h, ell=ell, mean_pair_mse=mse.mean(),
                                    periodic_gain=margins[h, ell], stable=margins[h, ell] < 1,
                                    lambda_alpha=gain, max_bound_ratio=ratio.max(),
                                    mean_j_demo=demo.mean(), mean_j_traj=trajectory.mean()))
                for seed, loss, jd, jt, bnd, rat in zip(SEEDS, mse, demo, trajectory, imitation_bound, ratio):
                    episodes.append(dict(n=n, model=model, h=h, ell=ell, seed=seed, mse=loss,
                                         j_demo=jd, j_traj=jt, imitation_bound=bnd, max_bound_ratio=rat))
                if (h, ell) in {(2, 50), (34, 1)}:
                    for t, value, limit in zip(range(1, STEPS+1), error.max(axis=1), bound):
                        profiles.append(dict(n=n, model=model, h=h, ell=ell, step=t,
                                             max_pair_error=value, bound=limit))
        print(f"Finished n={n}", flush=True)
    for name, rows in (("summary", summary), ("thresholds", thresholds),
                       ("impulse_profiles", profiles), ("episodes", episodes)):
        write(output / f"{name}.csv", rows)
    config = dict(dimensions=DIMENSIONS, seeds=list(SEEDS), steps=STEPS, pulse=PULSE,
                  history_max=H_MAX, execution_max=ELL_MAX, execution_slice_histories=HISTORIES,
                  rho=RHO, alpha=ALPHA, rate=RATE, policy_gain=GAIN)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    figures(output, summary, thresholds, profiles)


if __name__ == "__main__":
    main()
