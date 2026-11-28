"""Plot all saved case outcomes without dropping large or unfavorable errors."""
import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ese618-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / "results"
with (root / "cases.csv").open() as source:
    rows = list(csv.DictReader(source))

cases = {
    "short_one": ("Short context, one action", "#a44343", "x"),
    "short_chunk": ("Short context, two actions", "#2878b5", "s"),
    "long_one": ("Longer context, one action", "#268a64", "o"),
    "first_feasible_one": ("First usable context, one action", "#6f4aa1", "^"),
    "certified_one": ("First certified context, one action", "#bc7215", "D"),
    "expert": ("Expert", "#444444", "+"),
    "zero": ("Zero action", "#888888", "v"),
}
sizes = (2, 4, 8, 16, 32)


def save(fig, name):
    fig.savefig(root / f"{name}.pdf")
    fig.savefig(root / f"{name}.png", dpi=160)
    plt.close(fig)


def endpoints():
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), sharex=True, sharey=True,
                             layout="constrained")
    for ax, sensor, nonlinear in zip(axes.flat, ("expanding", "scalar")*2, ("False",)*2+("True",)*2):
        for j, (case, (label, color, marker)) in enumerate(cases.items()):
            selected = [r for r in rows if (r["sensor"], r["nonlinear"], r["case"])
                        == (sensor, nonlinear, case)]
            ax.scatter([sizes.index(int(r["n"]))+(j-3)*.09 for r in selected],
                       [float(r["end"])/.02 for r in selected], c=color, marker=marker,
                       s=24, label=label)
        ax.axhline(1, color="#666666", linewidth=.8, linestyle="--")
        model = "Sine" if nonlinear == "True" else "Linear"
        ax.set(title=f"{model} plant · {sensor} sensor", yscale="log",
               xticks=range(len(sizes)), xticklabels=sizes)
        ax.grid(axis="y", alpha=.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Final distance / initial distance")
    for ax in axes[-1]:
        ax.set_xlabel("State dimension")
    axes[0, 1].legend(fontsize=7, loc="best")
    save(fig, "all_case_responses")


def tracking():
    baselines = {(r["n"], r["sensor"], r["nonlinear"]): r for r in rows if r["case"] == "zero"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True, layout="constrained")
    for ax, key, label in zip(axes, ("tracking_mse", "warm_tracking_mse"), ("Equilibrium start", "Shared warm start")):
        selected = defaultdict(list)
        for row in rows:
            if row["case"] in ("expert", "zero"):
                continue
            baseline = baselines[row["n"], row["sensor"], row["nonlinear"]]
            selected[row["case"]].append(float(row[key])/float(baseline[key]))
        for j, case in enumerate(tuple(cases)[:5]):
            values = selected[case]
            _, color, marker = cases[case]
            offsets = [((i % 5)-2)*.035 for i in range(len(values))]
            ax.scatter([j+d for d in offsets], values, c=color, marker=marker, s=19, alpha=.7)
        ax.axhline(1, color="#666666", linewidth=.8, linestyle="--")
        ax.set(title=label, xticks=range(len(selected)),
               xticklabels=["Short, 1", "Short, 2", "Longer, 1", "First usable", "Certified"],
               yscale="log")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Tracking MSE / zero-action MSE")
    save(fig, "tracking_vs_zero")


if __name__ == "__main__":
    endpoints()
    tracking()
