"""One stress-test figure per theorem for stress_test/theorems/theorems.pdf."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "stress_test" / "results" / "bounds"
OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.size": 10, "legend.fontsize": 8})
read = lambda n: list(csv.DictReader(open(B / n)))
col = lambda rows, k: np.array([float(r[k]) for r in rows])


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); plt.close(fig)


# Theorem 1: impulse worst case vs Lambda, coloured by alpha; histogram after step 1.
m = read("main_bounds.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for a, c in zip(("0.25", "0.5", "0.75"), ("#1f77b4", "#ff7f0e", "#2ca02c")):
    s = [r for r in m if r["alpha"] == a]
    ax[0].scatter(col(s, "Lambda"), col(s, "impulse_ratio"), s=5, alpha=.4, color=c, label=f"$\\alpha={a}$")
ax[0].axhline(1, color="k", ls="--", lw=.8)
ax[0].set(xlabel="$\\Lambda_\\alpha(h,\\ell)$", ylabel="worst impulse response / bound",
          title="7,332 certified settings, 150 random loops")
ax[0].legend()
ax[1].hist(col(m, "impulse_ratio_after_first"), bins=np.linspace(0, 1, 41), color="#1f77b4")
ax[1].axvline(1, color="k", ls="--", lw=.8)
ax[1].set(xlabel="response / bound, after the first step", ylabel="settings", title="Largest value 0.79")
save(fig, "thm1")

# Theorem 2: initial-window worst case (upper & lower) and mid-chunk starts.
na = read("nonaligned.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
ax[0].scatter(col(m, "window_lower_ratio"), col(m, "window_upper_ratio"), s=5, alpha=.4)
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].axhline(1, color="k", ls="--", lw=.8); ax[0].axvline(1, color="k", ls="--", lw=.8)
ax[0].set(xlabel="worst window found (lower bound) / bound", ylabel="sum-of-blocks upper bound / bound",
          title="Worst initial history, chunk-aligned start", xlim=(0, 1.05), ylim=(0, 1.05))
for e, c in zip((2, 3, 5, 8), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
    s = [r for r in na if r["ell"] == str(e)]
    ax[1].scatter(col(s, "phase") + np.random.default_rng(e).uniform(-.2, .2, len(s)), col(s, "window_upper_ratio"),
                  s=6, alpha=.5, color=c, label=f"$\\ell={e}$")
ax[1].axhline(1, color="k", ls="--", lw=.8)
ax[1].set(xlabel="start offset inside the chunk, $k_0$", ylabel="upper bound / theorem bound",
          title="1,680 mid-chunk starts (largest 0.73)", ylim=(0, 1.05))
ax[1].legend()
save(fig, "thm2")

# Theorem 3: model-matched, coloured by mismatch.
md = read("model_bounds.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
mx = col(md, "M_x")
for sel, lab, c in ((mx == 0, "exact model, $M_x=0$", "#2ca02c"), (mx > 0, "mismatched, $M_x>0$", "#d62728")):
    ax[0].scatter(col(md, "Lambda2")[sel], col(md, "impulse_ratio_after_first")[sel], s=5, alpha=.4, color=c, label=lab)
ax[0].axhline(1, color="k", ls="--", lw=.8)
ax[0].set(xlabel="$\\Lambda''$", ylabel="worst response / bound, after step 1", title="7,824 certified settings, 233 loops")
ax[0].legend()
ax[1].hist([col(m, "impulse_ratio_after_first"), col(md, "impulse_ratio_after_first")], bins=np.linspace(0, 1, 41),
           label=["Theorem 1 bound", "Theorem 3 bound"], color=["#1f77b4", "#ff7f0e"])
ax[1].set(xlabel="response / bound, after step 1", ylabel="settings", title="Model-matched bound is much tighter (largest 0.986)")
ax[1].legend()
save(fig, "thm3")

# Theorem 4: nonlinear.
nl = read("nonlinear.csv")
fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
for v, c in zip(("0.0", "0.005", "0.01", "0.02"), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
    s = [r for r in nl if r["m"] == v]
    ax.scatter(col(s, "Lambda_loc"), col(s, "worst_ratio"), s=12, color=c, label=f"remainder size {v}")
ax.axhline(1, color="k", ls="--", lw=.8)
ax.set(xlabel="$\\Lambda_{\\mathrm{loc}}$", ylabel="largest error / bound over 40 trials",
       title="238 certified nonlinear settings (largest 0.91)")
ax.legend()
save(fig, "thm4")

# Theorem 5: sensor noise.
z = [r for r in read("reconstruction_noise.csv") if r["case"] == "pass" and r["sine"] == "False"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for sg, c in zip(("1e-06", "0.0001", "0.01"), ("#1f77b4", "#ff7f0e", "#2ca02c")):
    s = sorted([r for r in z if r["sigma"] == sg], key=lambda r: int(r["n"]))
    n = [int(r["n"]) for r in s]
    ax[0].semilogy(n, col(s, "max_reconstruction_error"), "o-", color=c, label=f"noise sd {float(sg):g}")
    ax[1].semilogy(n, np.maximum(col(s, "max_ratio"), 1e-6), "o-", color=c)
ax[1].axhline(1, color="k", ls="--", lw=.8)
for a in ax:
    a.set_xscale("log", base=2); a.set_xticks([2, 4, 8, 16], labels=["2", "4", "8", "16"]); a.set_xlabel("states")
ax[0].set(ylabel="largest reconstruction error", title="Estimates get much worse with dimension"); ax[0].legend()
ax[1].set(ylabel="response / bound", title="Bound still holds (largest 0.004)")
save(fig, "thm5")
