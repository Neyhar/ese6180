"""Show the early pulse responses and the certified envelope separately."""
import csv
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ese618-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / "results"
with (root / "pulses.csv").open() as source:
    rows = [r for r in csv.DictReader(source)
            if (r["n"], r["nonlinear"], r["sensor"]) == ("2", "False", "expanding")]
fig, (early, certified) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for case, label, color in (
    ("short_one", "2 readings, 1 action", "#a44343"),
    ("short_chunk", "2 readings, 2 actions", "#2878b5"),
    ("long_one", "7 readings, 1 action", "#268a64"),
):
    excerpt = [r for r in rows if r["case"] == case and int(r["step"]) <= 25]
    early.semilogy([int(r["step"]) for r in excerpt], [float(r["error"]) for r in excerpt],
                   color=color, label=label)
early.axhline(.02, color="#777777", ls=":", label="Initial state difference")
excerpt = [r for r in rows if r["case"] == "certified_one"]
steps = [int(r["step"]) for r in excerpt]
certified.semilogy(steps, [float(r["error"]) for r in excerpt], label="Measured")
certified.semilogy(steps, [float(r["bound"]) for r in excerpt], "--", label="Theorem bound")
early.set_title("Can more context replace action chunking?")
certified.set_title("27 readings, one action per plan")
for ax in (early, certified):
    ax.set(xlabel="Actions since the push", ylabel="Distance between the two states")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
fig.savefig(root / "writeup_pulse.pdf")
fig.savefig(root / "writeup_pulse.png", dpi=160)
plt.close(fig)
