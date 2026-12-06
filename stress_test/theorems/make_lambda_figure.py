"""How Lambda_alpha(h, l) depends on h, l and alpha, across several systems."""
from pathlib import Path
import math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stress_test import certificates as cert

# (label, C, rho, L). Random systems from bounds/main_bounds_all.csv (seed 1), chosen as the
# 6th easiest, the median and the 6th hardest by C^2 L / (1 - rho).
SYSTEMS = [
    ("note's example", 1.5, .9, 3.),
    ("Pitfalls pair", 6.9905, .9575, 1.1554),
    ("Example 7.37", math.sqrt(10), .5 + 1 / math.sqrt(10) + .01, 2.4),
    ("random #74 (easy)", 1.0, .36366, .10053),
    ("random #123 (typical)", 1.28308, .71280, 1.40613),
    ("random #35 (hard)", 10.7508, .80483, 2.40804),
]
lam = lambda h, l, s, a=.5: cert.delay_gain(h, l, s[1], s[3], s[2], a)
OUT = Path(__file__).resolve().parent / "figures"
fig, ax = plt.subplots(2, 2, figsize=(11, 8.2), layout="constrained")

a = ax[0, 0]
H = np.arange(1, 801)
for s in SYSTEMS:
    v = np.array([lam(h, 1, s) for h in H])
    a.semilogy(H, v, lw=1.4, label=s[0])
    h0 = H[np.argmax(v < 1)] if (v < 1).any() else None
    if h0:
        a.plot(h0, 1, "o", ms=4, color=a.lines[-1].get_color())
a.axhline(1, color="k", ls="--", lw=.8)
a.set(xscale="log", ylim=(1e-4, 1e6), xlabel="history $h$", ylabel="$\\Lambda_{1/2}(h,1)$",
      title="A. More history lowers $\\Lambda$ (one action per plan)")
a.legend(fontsize=8)

a = ax[0, 1]
s = SYSTEMS[0]
L_ = np.arange(1, 81)
for h, c in zip((40, 60, 80, 95), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
    a.plot(L_, [lam(h, l, s) for l in L_], color=c, lw=1.3, label=f"history {h}")
a.axhline(1, color="k", ls="--", lw=.8)
a.set(yscale="log", xlabel="chunk length $\\ell$", ylabel="$\\Lambda_{1/2}(h,\\ell)$",
      title="B. Chunk length: slow decline, sawtooth (note's example)")
a.legend(fontsize=8)

a = ax[1, 0]
for al, c in zip((.25, .5, .75, .99), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
    for s, ls in ((SYSTEMS[0], "-"), (SYSTEMS[4], ":")):
        a.semilogy(H[:300], [lam(h, 1, s, al) for h in H[:300]], ls, color=c, lw=1.3,
                   label=f"$\\alpha={al}$" if s is SYSTEMS[0] else None)
a.axhline(1, color="k", ls="--", lw=.8)
a.set(ylim=(1e-6, 1e8), xlabel="history $h$", ylabel="$\\Lambda_\\alpha(h,1)$",
      title="C. Larger $\\alpha$ (slower promised decay) certifies sooner")
a.legend(fontsize=8, title="solid: note's example\ndotted: random #123", title_fontsize=7.5)

a = ax[1, 1]
s = SYSTEMS[4]
for l, c in zip((1, 2, 4, 8, 16), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")):
    a.semilogy(H[:120], [lam(h, l, s) for h in H[:120]], color=c, lw=1.3, label=f"$\\ell={l}$")
a.axhline(1, color="k", ls="--", lw=.8)
a.set(xlabel="history $h$", ylabel="$\\Lambda_{1/2}(h,\\ell)$",
      title="D. Chunk length helps only at short history (random #123)")
a.legend(fontsize=8)
fig.savefig(OUT / "lambda_shape.pdf")
fig.savefig(OUT / "lambda_shape.png", dpi=140)

for s in SYSTEMS:
    print(s[0], [next((h for h in range(1, 3000) if lam(h, 1, s, a) < 1), None) for a in (.25, .5, .75, .99)])
