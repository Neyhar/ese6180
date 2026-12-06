"""Figure for stress_test/named_examples.py."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent / "results" / "named"
read = lambda n: list(csv.DictReader(open(R / n)))
COL = {1: "#1f77b4", 2: "#ff7f0e", 4: "#2ca02c", 16: "#9467bd"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
for a, (f, title) in zip(ax[:2], (("pitfalls_sweep.csv", "Pitfalls hard pair (linear)"),
                                  ("ex737_sweep.csv", "Example 7.37, linear plant"))):
    rows = read(f)
    for ell, c in COL.items():
        s = [r for r in rows if int(r["ell"]) == ell]
        a.plot([int(r["h"]) for r in s], [float(r["spectral"]) for r in s], color=c, lw=1.4,
               label=f"{ell} action{'s' if ell > 1 else ''} per plan")
    a.axhline(1, color="k", ls="--", lw=.8)
    cert = [int(r["h"]) for r in rows if r["ell"] == "1" and r["certified"] == "True"]
    if cert:
        a.axvspan(cert[0], 120, color="#2ca02c", alpha=.08)
        a.text(cert[0] + 1, 1.32, f"theorem certifies\n1 action from h = {cert[0]}", fontsize=8.5, va="top")
    else:
        a.text(118, 1.32, "theorem certifies nothing\nbelow h = 120", fontsize=8.5, va="top", ha="right")
    a.set(xscale="log", ylim=(.5, 1.35), xlabel="history h (readings)", title=title,
          ylabel="long-run growth of a kick per step\n(above 1 = blows up)")
    a.legend(loc="lower left", fontsize=8)
rows = read("sine_checks.csv")
a = ax[2]
for ell, c in COL.items():
    s = sorted([r for r in rows if int(r["ell"]) == ell], key=lambda r: int(r["h"]))
    if s:
        a.plot([int(r["h"]) for r in s], [float(r["returns_to_origin"]) for r in s], "o-", ms=3, color=c,
               label=f"{ell} action{'s' if ell > 1 else ''} per plan")
cert = min(int(r["h"]) for r in rows if r["certified"] == "True")
a.axvspan(cert, 100, color="#2ca02c", alpha=.08)
a.text(cert + 1, .5, f"certified\nfrom h = {cert}", fontsize=8.5)
a.set(xscale="log", ylim=(-.03, 1.05), xlabel="history h (readings)", title="Example 7.37, sine plant",
      ylabel="fraction of 400 small starts\nthat return to the origin")
a.legend(loc="center right", fontsize=8)
fig.savefig(R / "named_examples.png", dpi=150)
fig.savefig(R / "named_examples.pdf")

# ---- time traces of a worst-direction kick, and Theorems 2/3/5 on the named systems
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stress_test import certificates as cert, linear_loops as ll
from stress_test.named_examples import pitfalls, ex737

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
for a, (s, cells, title) in zip(ax, ((ex737(), [(2, 1), (2, 16), (11, 1), (61, 1)], "Example 7.37 (linear)"),
                                     (pitfalls(), [(4, 1), (4, 16), (9, 1)], "Pitfalls hard pair"))):
    for (h, ell), c in zip(cells, ("#d62728", "#ff7f0e", "#1f77b4", "#2ca02c")):
        imp = ll.impulse_norms(s["A"], s["B"], s["K"], s["F"], h, ell, 300)[0]
        a.semilogy(np.arange(1, 301), imp, color=c, lw=1.4,
                   label=f"history {h}, {ell} action{'s' if ell > 1 else ''} per plan")
        lam, Cb, rate = cert.transient(h, ell, s["C"], s["L"], s["rho"])
        if Cb:
            a.semilogy(np.arange(1, 301), Cb * rate ** np.arange(300), "--", color=c, lw=1, label="theorem's limit for that setting")
    a.axhline(1, color="gray", ls=":", lw=.8)
    a.set(xlabel="steps after a kick of size 1 (worst direction)", ylabel="size of the kick's effect",
          title=title, ylim=(1e-12, 1e8))
    a.legend(fontsize=8, loc="lower left")
fig.savefig(R / "named_traces.pdf"); fig.savefig(R / "named_traces.png", dpi=150)

x = read("extras.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
for ell, c in COL.items():
    s_ = [r for r in x if r["theorem"] == "2" and int(r["ell"]) == ell]
    ax[0].plot([int(r["h"]) for r in s_], [float(r["ratio"]) for r in s_], "o-", color=c, label=f"{ell} per plan")
    s_ = [r for r in x if r["theorem"] == "3" and int(r["ell"]) == ell]
    ax[1].plot([int(r["h"]) for r in s_], [float(r["ratio"]) for r in s_], "o-", color=c, label=f"{ell} per plan")
ax[0].set(title="Theorem 2 on Example 7.37:\nworst starting history", xlabel="history h", ylabel="worst response ÷ limit", ylim=(0, 1.05))
ax[1].set(title="Theorem 3 on the Pitfalls pair:\ncertified from h = 29 (Theorem 1: never below 120)", xlabel="history h",
          ylabel="worst response ÷ limit", ylim=(0, 1.05), xscale="log")
for a in ax[:2]:
    a.axhline(1, color="k", ls="--", lw=.8); a.legend(fontsize=8)
s5 = [r for r in x if r["theorem"] == "5"]
lab = [f"{'sine' if 'sine' in r['system'] else 'linear'}, h={r['h']}, noise {float(r['Lambda']):g}" for r in s5]
ax[2].barh(range(len(s5)), [float(r["ratio"]) for r in s5], color="#1f77b4")
ax[2].set_yticks(range(len(s5)), lab, fontsize=8)
ax[2].axvline(1, color="k", ls="--", lw=.8)
ax[2].set(xscale="log", xlim=(1e-4, 2), title="Theorem 5 on Example 7.37:\nnoisy sensor readings", xlabel="worst response ÷ limit")
fig.savefig(R / "named_extras.pdf"); fig.savefig(R / "named_extras.png", dpi=150)
