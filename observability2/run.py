"""Compare stale-state roll-forward certificates and measured stability."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ese618-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RHO = 0.5 + np.sqrt(0.1)
GAIN = 2.4
ALPHA = 0.5
RATE = RHO ** (1 - ALPHA)
Q = RHO ** ALPHA
A = np.array([[0.5, 1.0], [0.1, 0.5]])
SEEDS = (618, 619, 620, 621, 622)


def plant(x, u, nonlinear):
    coupling = np.sin(x[..., 0]) if nonlinear else x[..., 0]
    return np.stack((0.5 * x[..., 0] + x[..., 1],
                     0.5 * x[..., 1] + 0.1 * coupling + u), axis=-1)


def norm(x):
    return np.linalg.norm(x * [1 / np.sqrt(10), 1], axis=-1)


def reconstruct(outputs):
    """First row of the plant is independent of the applied input."""
    return np.stack((outputs[0], outputs[1] - 0.5 * outputs[0]), axis=-1)


def certificate(h, ell, *, policy_gain=GAIN):
    p, r = divmod(h - 1, ell)
    tail = ell * Q**ell / (1 - Q**ell)
    gamma = Q**((p + 1) * ell) * (ell - r + tail)
    gain = policy_gain / RHO * gamma
    sigma = Q**(h - 1) * max(Q**k * (k + tail) for k in range(ell))
    constant = 1 + policy_gain * sigma / (RHO * (1 - gain)) if gain < 1 else np.nan
    return gain, constant


def local_rate(h, ell):
    """Exact linear boundary map, also the nonlinear Jacobian at zero."""
    history = np.eye(2 * h).reshape(h, 2, 2 * h)
    simulated = history[0].copy()
    for _ in range(h - 1):
        simulated = A @ simulated
    for _ in range(ell):
        current = A @ history[-1]
        current[1] += GAIN * simulated[1]
        history = np.concatenate((history[1:], current[None]))
        simulated = A @ simulated
    return max(abs(np.linalg.eigvals(history.reshape(2 * h, 2 * h))))**(1 / ell)


def episode_data(nonlinear, max_h, steps, seeds=SEEDS):
    # Shared expert warm-up makes x_0 and the overlapping histories identical.
    rngs = [np.random.default_rng(seed) for seed in seeds]
    initial = np.array([rng.normal(size=2) for rng in rngs])
    expert = np.empty((max_h + steps, len(seeds), 2))
    expert[0] = initial
    for t in range(len(expert) - 1):
        warmup_input = 0.4 * np.cos(t / 5 + initial[:, 0]) if t < max_h - 1 else 0
        expert[t + 1] = plant(expert[t], -0.2 * expert[t, :, 1] + warmup_input, nonlinear)
    noise = np.array([rng.normal(scale=.02, size=steps) for rng in rngs]).T
    return expert, noise


def rollout(h, ell, expert, noise, nonlinear, fresh=False):
    """Batch nominal and actuated copies. Keep the expert for on-demo plans."""
    steps, trials = noise.shape
    start = len(expert) - steps - 1
    paths = np.empty((len(expert), 2, trials, 2))
    paths[:start + 1] = expert[:start + 1, None]
    demo_error = np.empty_like(noise)
    reconstruction_error = 0.0

    for t in range(start, start + steps, ell):
        oldest = t - h + 1
        observed = np.concatenate((paths[oldest:oldest + 2, ..., 0],
                                   expert[oldest:oldest + 2, None, :, 0]), axis=1)
        simulated = reconstruct(observed)
        expected = np.concatenate((paths[oldest], expert[oldest, None]), axis=0)
        reconstruction_error = max(reconstruction_error,
                                   float(np.max(norm(simulated - expected) /
                                                (1 + norm(expected)))))
        if fresh:
            # Oracle present-state baseline. With noiseless outputs, the last
            # two outputs and most recent action give this same state.
            simulated = np.concatenate((paths[t], expert[t, None]), axis=0)
        else:
            for _ in range(h - 1):
                # Simulator plant subtracts GAIN*x2, which cancels its policy.
                simulated = plant(simulated, 0, nonlinear)
        for s in range(t, min(t + ell, start + steps)):
            plan = GAIN * simulated[..., 1]
            perturbation = np.stack((np.zeros(trials), noise[s - start]))
            paths[s + 1] = plant(paths[s], plan[:2] + perturbation, nonlinear)
            demo_error[s - start] = np.abs(-0.2 * expert[s, :, 1] - plan[2])
            simulated = plant(simulated, 0, nonlinear)

    deployed = paths[start + 1:]
    delta = norm(deployed[:, 1] - deployed[:, 0])
    error = deployed[:, 0, :, 0] - expert[start + 1:, :, 0]
    return delta, error, demo_error, reconstruction_error


def run(output, max_history, max_chunk, steps):
    shape = (max_history - 1, max_chunk)
    gains = np.empty(shape)
    rates = np.empty(shape)
    for i, h in enumerate(range(2, max_history + 1)):
        for j, ell in enumerate(range(1, max_chunk + 1)):
            gains[i, j], _ = certificate(h, ell)
            rates[i, j] = local_rate(h, ell)

    rows, paired = [], {}
    for nonlinear in (False, True):
        name = "nonlinear" if nonlinear else "linear"
        expert, noise = episode_data(nonlinear, max_history, steps)
        forcing = np.empty_like(noise)
        response = np.zeros(len(SEEDS))
        for i, kick in enumerate(noise):
            response = RATE * response + abs(kick)
            forcing[i] = response
        for h in range(2, max_history + 1):
            for ell in range(1, max_chunk + 1):
                gain, constant = certificate(h, ell)
                delta, error, demo, residual = rollout(h, ell, expert, noise, nonlinear)
                if residual > 1e-12:
                    raise RuntimeError(f"History reconstruction failed: {name}, {h}, {ell}")
                if gain < 1:
                    bound = constant * forcing
                    if np.any(delta > bound + 1e-10):
                        raise RuntimeError(f"Pairwise bound violated: {name}, {h}, {ell}")
                    if np.any(abs(error).sum(axis=0) / np.sqrt(10)
                              > constant / (1 - RATE) * demo.sum(axis=0) + 1e-10):
                        raise RuntimeError(f"Imitation bound violated: {name}, {h}, {ell}")
                for i, seed in enumerate(SEEDS):
                    rows.append(dict(model=name, history=h, chunk=ell, seed=seed,
                                     lambda_alpha=gain, certified=gain < 1,
                                     local_rate=rates[h-2, ell-1],
                                     reconstruction_relative_error=residual,
                                     peak_pair_error=delta[:, i].max(),
                                     pair_tail_rms=np.sqrt(np.mean(delta[-20:, i]**2)),
                                     bound_ratio=np.max(delta[:, i] / bound[:, i])
                                     if gain < 1 else np.nan,
                                     j_demo=demo[:, i].sum(),
                                     j_traj=abs(error[:, i]).sum()))
                if ell == 1 and h in (2, max_history):
                    paired[name, f"Stale, h={h}"] = delta[:, 0]
        paired[name, "Fresh state"] = rollout(
            2, 1, expert, noise, nonlinear, fresh=True)[0][:, 0]

    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(output, gains, rates, paired)
    print(f"{len(rows)} evaluations, {sum(row['certified'] for row in rows)} certified")
    print("h  shortest certified  shortest Schur-stable")
    for h, (gain_row, rate_row) in enumerate(zip(gains, rates), start=2):
        first = [next((j for j, x in enumerate(row, 1) if x < 1), None)
                 for row in (gain_row, rate_row)]
        print(h, *first)


def plot(output, gains, rates, paired):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    histories, chunks = gains.shape
    for ax, values, title in zip(axes[0], (gains, rates),
                                 ("Theorem certificate", "Linear stability / nonlinear local stability")):
        ax.imshow(values < 1, origin="lower", aspect="auto", cmap="Blues",
                  vmin=-.1, vmax=1.25, extent=(.5, chunks+.5, 1.5, histories+1.5))
        ax.set(xlabel="Executed chunk length", ylabel="History length", title=title)
        ax.text(.98, .96, "Blue = passes", ha="right", va="top",
                transform=ax.transAxes, bbox=dict(facecolor="white", edgecolor="none"))
    for ax, model in zip(axes[1], ("linear", "nonlinear")):
        for (name, label), curve in paired.items():
            if name == model:
                ax.semilogy(np.arange(1, len(curve)+1), curve, label=label)
        ax.set(xlabel="Step", ylabel="Paired state error", title=f"{model.capitalize()}, one-step execution")
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(output / "stability.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--max-history", type=int, default=36)
    parser.add_argument("--max-chunk", type=int, default=56)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.max_history < 2 or min(args.max_chunk, args.steps) < 1:
        parser.error("Need at least two observations, one chunk length and one step.")
    run(args.output, args.max_history, args.max_chunk, args.steps)
