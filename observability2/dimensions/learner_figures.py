"""Summarize the paired learner grid using the primary pitfalls test cases."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from .learner import SETTINGS
from .run import plt, save, write


def main():
    output = Path(__file__).parent / "results" / "pitfalls_learner"
    figures = Path(__file__).resolve().parents[2] / "final-report" / "dimensions" / "figures"
    groups = defaultdict(dict)
    with (output / "metrics.csv").open() as source:
        for row in csv.DictReader(source):
            key = (int(row["n"]), row["nonlinear"], row["training"], row["sensor"],
                   int(row["history"]), int(row["execution"]))
            seed = int(row["seed"])
            assert seed not in groups[key]
            groups[key][seed] = float(row["farthest_hidden_mse"])
    expected = sum(len(SETTINGS.histories(n)) for n in SETTINGS.dimensions) * 8 * len(SETTINGS.executions)
    assert len(groups) == expected
    assert all(set(seeds) == set(SETTINGS.seeds) for seeds in groups.values())
    means = {key: np.mean(list(seeds.values())) for key, seeds in groups.items()}
    write(output / "focused_summary.csv", [
        dict(n=n, nonlinear=nonlinear, training=training, sensor=sensor, history=h,
             execution=ell, mean_farthest_mse=mean)
        for (n, nonlinear, training, sensor, h, ell), mean in means.items()
    ])
    for sweep in ("history", "execution"):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
        for ax, (n, nonlinear) in zip(axes.flat, ((4, "False"), (32, "False"), (4, "True"), (32, "True"))):
            grid = SETTINGS.histories(n) if sweep == "history" else SETTINGS.executions
            for training, color in (("narrow", "#2878b5"), ("recovery", "#a44343")):
                for sensor, style in (("expanding", "-"), ("scalar", "--")):
                    cells = [(h, 1) for h in grid] if sweep == "history" else [(n, ell) for ell in grid]
                    y = [means[n, nonlinear, training, sensor, h, ell] for h, ell in cells]
                    ax.semilogy(grid, y, style, color=color, label=f"{training}, {sensor}")
            ax.set(title=f"{n} states, {'sine' if nonlinear == 'True' else 'linear'} plant",
                   xlabel="Observation history" if sweep == "history" else "Actions executed per plan",
                   ylabel="Mean full-state tracking error squared")
            ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        save(fig, figures, f"learner_{sweep}")


if __name__ == "__main__":
    main()
