"""Regenerate the focused, single-pulse comparisons."""
import csv
import json
from pathlib import Path

from run import ALPHA, GAIN, RATE, RHO, certificate, episode_data, local_rate, np, plt, rollout

HISTORIES = (2, 8, 11, 34)
MAX_HISTORY = 36
MAX_CHUNK = 56
STEPS = 200
SEEDS = tuple(range(618, 658))
PULSE = 0.02
COLORS = ("#2878b5", "#d67a17", "#8c4d9e", "#268a64")


def write_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save(fig, output, name):
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=175)
    plt.close(fig)


def error_line(ax, points, cells, color, label):
    mse = [cell["mean_pair_mse"] for cell in cells]
    ax.plot(points, mse, "o-", ms=3, color=color, label=label)
    unstable = [i for i, cell in enumerate(cells) if cell["local_rate"] > 1]
    ax.scatter([points[i] for i in unstable], [mse[i] for i in unstable],
               marker="x", color="#c63131", s=26, zorder=5)
    certified = [i for i, cell in enumerate(cells) if cell["certified"]]
    ax.scatter([points[i] for i in certified], [mse[i] for i in certified],
               facecolors="none", edgecolors="#222222", s=40, zorder=4)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    history_fig, history_axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    execution_fig, execution_axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    bound_fig, bound_axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    history_grid = tuple(range(2, MAX_HISTORY + 1))
    execution_grid = tuple(range(1, MAX_CHUNK + 1))
    pairs = {(h, 1) for h in history_grid} | {(h, ell) for h in HISTORIES for ell in execution_grid}
    evidence_cases = ((2, 50), (34, 1))
    times = np.arange(1, STEPS + 1)
    impulse = np.zeros((STEPS, len(SEEDS)))
    impulse[0] = PULSE
    rows, episode_rows, profiles = [], [], []

    for i, nonlinear in enumerate((False, True)):
        model = "nonlinear" if nonlinear else "linear"
        expert, _ = episode_data(nonlinear, MAX_HISTORY, STEPS, SEEDS)
        cells = {}
        for h, ell in sorted(pairs):
            gain, constant = certificate(h, ell)
            certified = gain < 1
            delta, error, demo, residual = rollout(h, ell, expert, impulse, nonlinear)
            bound = constant * PULSE * RATE**(times - 1)
            traj = np.abs(error).sum(axis=0)
            demo = demo.sum(axis=0)
            imitation_bound = np.sqrt(10) * constant / (1 - RATE) * demo
            if not np.isfinite(delta).all() or residual > 1e-12:
                raise RuntimeError(f"Invalid rollout or reconstruction for {model}, {h}, {ell}")
            if certified and (np.any(delta > bound[:, None] + 1e-12)
                              or np.any(traj > imitation_bound + 1e-12)):
                raise RuntimeError(f"Certified bound violated for {model}, {h}, {ell}")
            mse = np.mean(delta**2, axis=0)
            ratios = np.max(delta / bound[:, None], axis=0) if certified else np.full(len(SEEDS), np.nan)
            cell = dict(model=model, history=h, chunk=ell, episodes=len(SEEDS),
                        mean_pair_mse=mse.mean(), local_rate=local_rate(h, ell),
                        lambda_alpha=gain, certified=certified,
                        max_bound_ratio=ratios.max(), mean_j_demo=demo.mean(),
                        mean_j_traj=traj.mean(), mean_imitation_bound=imitation_bound.mean())
            cells[h, ell] = cell
            rows.append(cell)
            for seed, loss, jd, jt, upper, ratio in zip(SEEDS, mse, demo, traj, imitation_bound, ratios):
                episode_rows.append(dict(model=model, history=h, chunk=ell, seed=seed,
                                         pair_mse=loss, j_demo=jd, j_traj=jt,
                                         imitation_bound=upper, max_bound_ratio=ratio))
            if (h, ell) in evidence_cases:
                measured = delta.max(axis=1)
                color = COLORS[evidence_cases.index((h, ell))]
                ax = bound_axes[i]
                ax.plot(times, np.where(measured > 0, measured, np.nan), color=color,
                        label=f"h={h}, ℓ={ell} · measured max")
                ax.plot(times, bound, "--", color=color, label=f"h={h}, ℓ={ell} · bound")
                for t, value, limit in zip(times, measured, bound):
                    profiles.append(dict(model=model, history=h, chunk=ell, step=t,
                                         max_pair_error=value, perturbation_bound=limit))

        ax = history_axes[i]
        error_line(ax, history_grid, [cells[h, 1] for h in history_grid], COLORS[0], "One action")
        ax.set(xlabel="Number of observations", xticks=[2, 8, 11, 18, 26, 34])
        ax = execution_axes[i]
        for h, color in zip(HISTORIES, COLORS):
            error_line(ax, execution_grid, [cells[h, ell] for ell in execution_grid], color, f"h={h}")
        ax.set(xlabel="Actions executed before replanning", xticks=[1, 8, 16, 24, 32, 40, 49, 56])
        zoom = ax.inset_axes([.40, .29, .53, .40])
        for h, color in zip(HISTORIES, COLORS):
            error_line(zoom, execution_grid, [cells[h, ell] for ell in execution_grid], color, f"h={h}")
        zoom.set(yscale="log", ylim=(2e-6, 3e-5), xticks=[1, 16, 34, 56],
                 yticks=[3e-6, 1e-5, 3e-5], title="Low-error range")
        zoom.tick_params(labelsize=7)
        zoom.grid(alpha=.2)
        for ax in (history_axes[i], execution_axes[i]):
            ax.set(title=model.capitalize(), ylabel="Mean squared paired state error", yscale="log")
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        ax = bound_axes[i]
        ax.set(title=model.capitalize(), xlabel="Steps after pulse",
               ylabel="Paired state error", yscale="log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

    legend_note = "Red × marks an unstable linearization. Open circles mark theorem certificates."
    history_fig.suptitle(f"1. Can longer history stabilize one-action execution?\n{legend_note}")
    execution_fig.suptitle(f"2. How does history change the effect of chunk length?\n{legend_note}")
    bound_fig.suptitle("3. Does the measured response stay below the theorem’s bound?")
    for fig, name in ((history_fig, "overview_history"), (execution_fig, "overview_execution"),
                      (bound_fig, "impulse_bound")):
        save(fig, output, name)
    write_table(output / "focused_summary.csv", rows)
    write_table(output / "focused_episode_metrics.csv", episode_rows)
    write_table(output / "temporal_profiles.csv", profiles)
    config = dict(seeds=SEEDS, steps=STEPS, pulse=PULSE, pulse_time=0, histories=history_grid,
                  execution_slice_histories=HISTORIES, chunks=execution_grid,
                  rho=RHO, alpha=ALPHA, target_rate=RATE, policy_gain=GAIN)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{len(episode_rows)} paired episodes. {sum(row['certified'] for row in rows)} certified settings.")


if __name__ == "__main__":
    main(Path(__file__).parent / "results" / "focused")
