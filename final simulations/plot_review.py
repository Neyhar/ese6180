"""Show the certificate margin and resolve tracking errors near zero action."""
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ese618-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def load(name):
    with (RESULTS / name).open() as source:
        return list(csv.DictReader(source))


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.pdf")
    fig.savefig(RESULTS / f"{name}.png", dpi=160)
    plt.close(fig)


def certificate(rows):
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    dimensions = (2, 4, 8, 16, 32)
    variants = ((False, "expanding"), (False, "scalar"), (True, "expanding"), (True, "scalar"))
    for j, (sine, sensor) in enumerate(variants):
        cases = [r for r in rows if (r["case"],r["nonlinear"],r["sensor"])
                 == ("certified_one",str(sine),sensor)]
        assert len(cases) == len(dimensions)
        ax.scatter([dimensions.index(int(r["n"]))+(j-1.5)*.13 for r in cases],
                   [float(r["bound_ratio"]) for r in cases],
                   marker="s" if sine else "o", color="#2878b5" if sensor=="expanding" else "#a44343",
                   label=f"{'Sine' if sine else 'Linear'}, {sensor}")
    ax.axhline(1, color="#666666", ls="--", linewidth=.9, label="Error reaches bound")
    ax.set(xlabel="State dimension", ylabel="Largest error / bound over 200 actions",
           xticks=range(len(dimensions)), xticklabels=dimensions, yscale="log", ylim=(.012, 1.35))
    ax.grid(axis="y", alpha=.25)
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    save(fig, "review_certificate")


def tracking(rows):
    baselines = {(r["n"],r["nonlinear"],r["sensor"]): r for r in rows if r["case"]=="zero"}
    settings = ("short_chunk", "long_one", "first_feasible_one", "certified_one")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    for ax, (metric, start) in zip(axes, (("tracking_mse","Equilibrium start"),
                                          ("warm_tracking_mse","Shared warm start"))):
        for j, case in enumerate(settings):
            group = [r for r in rows if r["case"]==case]
            for k, sensor in enumerate(("expanding", "scalar")):
                subset = [r for r in group if r["sensor"]==sensor]
                values = [float(r[metric])/float(baselines[r["n"],r["nonlinear"],sensor][metric])
                          for r in subset]
                offsets = np.linspace(-.075,.075,len(values))
                ax.scatter(j+(k-.5)*.24+offsets, values, s=14, alpha=.75,
                           color=("#2878b5","#a44343")[k], label=sensor if j==0 else None)
        ax.axhline(1, color="#666666", ls="--", linewidth=.9)
        ax.set(title=start, yscale="log", xticks=range(4),
               xticklabels=["Short, 2", "Longer, 1", "First usable", "Certified"],
               yticks=[1, 2, 5, 10], yticklabels=["1", "2", "5", "10"])
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Tracking MSE / zero-action MSE")
    axes[1].legend(fontsize=8)
    save(fig, "review_tracking")


def transition_grid(rows):
    from matplotlib.colors import ListedColormap

    sizes = (2, 4, 8, 16, 32)
    cases = ("short_one", "short_chunk", "long_one", "first_feasible_one")
    labels = ("Short context, one action", "Same context, two actions",
              "Longer context, one action", "First usable context, one action")
    index = {(r["sensor"], r["nonlinear"], int(r["n"]), r["case"]): r for r in rows}
    cmap = ListedColormap(("#eeeeee", "#f4d5d1", "#d8eadb"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), layout="constrained")
    for ax, nonlinear, sensor in zip(axes.flat, ("False",)*2+("True",)*2,
                                     ("expanding", "scalar")*2):
        cells = np.zeros((len(cases), len(sizes)))
        for i, case in enumerate(cases):
            for j, n in enumerate(sizes):
                row = index.get((sensor, nonlinear, n, case))
                if row is None:
                    label = "—"
                else:
                    grew = float(row["end"]) > .02
                    cells[i, j] = 1 if grew else 2
                    label = f"{'Grew' if grew else 'Shrank'}\n({row['h']}, {row['ell']})"
                ax.text(j, i, label, ha="center", va="center", fontsize=9)
        ax.imshow(cells, cmap=cmap, vmin=0, vmax=2, aspect="auto")
        ax.set(title=f"{'Linear' if nonlinear == 'False' else 'Sine'} plant · {sensor} sensor",
               xticks=range(len(sizes)), xticklabels=sizes,
               yticks=range(len(cases)), yticklabels=labels, xlabel="Number of states")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, "review_transition_grid")


if __name__ == "__main__":
    data = load("cases.csv")
    transition_grid(data)
    certificate(data)
    tracking(data)
