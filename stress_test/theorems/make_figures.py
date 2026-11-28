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


# Theorem 1: how close the worst disturbance came to the promised limit.
m = read("main_bounds_all.csv")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
for a, c in zip(("0.25", "0.5", "0.75"), ("#1f77b4", "#ff7f0e", "#2ca02c")):
    s = [r for r in m if r["alpha"] == a]
    ax[0].scatter(col(s, "Lambda"), col(s, "impulse_ratio"), s=5, alpha=.4, color=c,
                  label=f"promised decay speed set by $\\alpha={a}$")
ax[0].axhline(1, color="k", ls="--", lw=.8)
ax[0].text(0.99, 1.02, "the theorem's limit", ha="right", va="bottom", fontsize=8)
ax[0].set(xlabel="certificate score $\\Lambda$  (0 = passes easily, 1 = barely passes)",
          ylabel="worst actual response ÷ promised limit",
          title="Every test stayed under the limit", ylim=(0, 1.12))
ax[0].legend(loc="center right")
ax[1].hist(col(m, "impulse_ratio_after_first"), bins=np.linspace(0, 1, 41), color="#1f77b4")
ax[1].axvline(1, color="k", ls="--", lw=.8)
ax[1].text(0.98, ax[1].get_ylim()[1]*0.95, "limit", ha="right", va="top", fontsize=8)
ax[1].set(xlabel="worst actual response ÷ promised limit (from step 2 on)",
          ylabel="number of tests", title="Typical test used about 20% of the limit")
save(fig, "thm1")

# Theorem 2: worst starting history, and starting in the middle of a chunk.
na = read("nonaligned.csv")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
ax[0].scatter(col(m, "window_lower_ratio"), col(m, "window_upper_ratio"), s=5, alpha=.4)
ax[0].plot([0, 1], [0, 1], "k:", lw=.8)
ax[0].axhline(1, color="k", ls="--", lw=.8); ax[0].axvline(1, color="k", ls="--", lw=.8)
ax[0].text(1.0, 1.02, "the theorem's limit", ha="right", va="bottom", fontsize=8)
ax[0].set(xlabel="worst starting history we found ÷ limit",
          ylabel="most it could possibly be ÷ limit",
          title="Worst starting history stays under the limit", xlim=(0, 1.08), ylim=(0, 1.12))
for e, c in zip((2, 3, 5, 8), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
    s_ = [r for r in na if r["ell"] == str(e)]
    ax[1].scatter(col(s_, "phase") + np.random.default_rng(e).uniform(-.2, .2, len(s_)),
                  col(s_, "window_upper_ratio"), s=6, alpha=.5, color=c, label=f"chunks of {e} actions")
ax[1].axhline(1, color="k", ls="--", lw=.8)
ax[1].set(xlabel="how many actions into a chunk we start",
          ylabel="most it could possibly be ÷ limit",
          title="Starting mid-chunk also stays under", ylim=(0, 1.12))
ax[1].legend(loc="upper right")
save(fig, "thm2")

# Theorem 3: model-matched.
md = read("model_bounds.csv")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
mx = col(md, "M_x")
for sel, lab, c in ((mx == 0, "simulator matches the plant exactly", "#2ca02c"),
                    (mx > 0, "simulator is slightly wrong", "#d62728")):
    ax[0].scatter(col(md, "Lambda2")[sel], col(md, "impulse_ratio_after_first")[sel], s=5, alpha=.4, color=c, label=lab)
ax[0].axhline(1, color="k", ls="--", lw=.8)
ax[0].text(0.99, 1.02, "the theorem's limit", ha="right", va="bottom", fontsize=8)
ax[0].set(xlabel="certificate score $\\Lambda''$  (0 = passes easily, 1 = barely passes)",
          ylabel="worst actual response ÷ limit (from step 2 on)",
          title="Every test stayed under the limit", ylim=(0, 1.12))
ax[0].legend(loc="center right")
ax[1].hist([col(m, "impulse_ratio_after_first"), col(md, "impulse_ratio_after_first")], bins=np.linspace(0, 1, 41),
           label=["Theorem 1's limit (cautious)", "Theorem 3's limit (model-based)"], color=["#1f77b4", "#ff7f0e"])
ax[1].set(xlabel="worst actual response ÷ limit (from step 2 on)", ylabel="number of tests",
          title="Theorem 3's limit is much closer to reality")
ax[1].legend()
save(fig, "thm3")

# Theorem 4: nonlinear.
nl = read("nonlinear.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.9), layout="constrained")
for v, c in zip(("0.0", "0.005", "0.01", "0.02"), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
    s_ = [r for r in nl if r["m"] == v]
    ax.scatter(col(s_, "Lambda_loc"), col(s_, "worst_ratio"), s=12, color=c,
               label="purely linear" if v == "0.0" else f"nonlinearity of size {v}")
ax.axhline(1, color="k", ls="--", lw=.8)
ax.text(0.99, 1.02, "the theorem's limit", ha="right", va="bottom", fontsize=8)
ax.set(xlabel="certificate score $\\Lambda_{\\mathrm{loc}}$  (0 = passes easily, 1 = barely passes)",
       ylabel="worst response in 40 tries ÷ limit", title="Nonlinear systems stay under the limit too", ylim=(0, 1.12))
ax.legend()
save(fig, "thm4")

# Theorem 5: sensor noise.
z = [r for r in read("reconstruction_noise.csv") if r["case"] == "pass" and r["sine"] == "False"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
for sg, c in zip(("1e-06", "0.0001", "0.01"), ("#1f77b4", "#ff7f0e", "#2ca02c")):
    s_ = sorted([r for r in z if r["sigma"] == sg], key=lambda r: int(r["n"]))
    n = [int(r["n"]) for r in s_]
    ax[0].semilogy(n, col(s_, "max_reconstruction_error"), "o-", color=c, label=f"sensor noise {float(sg):g}")
    ax[1].semilogy(n, np.maximum(col(s_, "max_ratio"), 1e-6), "o-", color=c)
ax[1].axhline(1, color="k", ls="--", lw=.8)
ax[1].text(15.5, 1.15, "the theorem's limit", ha="right", va="bottom", fontsize=8)
for a_ in ax:
    a_.set_xscale("log", base=2); a_.set_xticks([2, 4, 8, 16], labels=["2", "4", "8", "16"])
    a_.set_xlabel("number of states in the system")
ax[0].set(ylabel="largest error in the state estimate", title="Noisy sensors give bad estimates in big systems")
ax[0].legend()
ax[1].set(ylabel="worst actual response ÷ limit", title="...but the response stays far under the limit", ylim=(1e-6, 5))
save(fig, "thm5")

# Above one: what happens when the certificate fails (stress_test/above_one.py).
r = list(csv.DictReader(open(ROOT / "stress_test" / "results" / "above_one" / "above_one_all.csv")))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
for a_, fam, t in zip(ax, ("random", "alternating"), ("150 random systems", "150 systems with a sign-flipping controller")):
    s_ = [x for x in r if x["family"] == fam]
    L, R = col(s_, "Lambda"), col(s_, "rate"); u = R >= 1
    a_.scatter(L[~u], R[~u], s=4, alpha=.35, color="#1f77b4", label="kick dies out")
    a_.scatter(L[u], R[u], s=6, alpha=.6, color="#d62728", label="kick grows forever")
    a_.axvline(1, color="k", ls="--", lw=.8); a_.axhline(1, color="gray", ls=":", lw=.8)
    a_.set_xscale("log")
    a_.set(xlabel="certificate score $\\Lambda$ (left of dashed line: safety promised)",
           ylabel="long-run change in a kick per step\n(above 1 = it grows)", title=t, ylim=(0, 1.6))
    a_.text(.97, .97, f"unstable: {u[L >= 1].sum()} of {(L >= 1).sum()} failing settings\n"
            f"unstable: 0 of {(L < 1).sum()} certified settings", transform=a_.transAxes,
            ha="right", va="top", fontsize=8.5, bbox=dict(fc="white", ec="0.8"))
    a_.legend(loc="lower left")
save(fig, "above_one")

# Conservatism: history the certificate asks for vs history actually needed.
c = read("conservatism.csv")
fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
jit = np.random.default_rng(0)
for k, lab, cl, mk in (("cert_half_from", "Theorem 1 at the standard speed ($\\alpha=1/2$)", "#1f77b4", "o"),
                       ("cert_any_rate_from", "Theorem 1 at the most lenient speed", "#ff7f0e", "s"),
                       ("cert_model_from", "Theorem 3 (model-based)", "#2ca02c", "^")):
    pts = [(float(x["exact_stable_from"]), float(x[k])) for x in c if x["exact_stable_from"] and x[k]]
    xx, yy = map(np.array, zip(*pts))
    ax.scatter(xx * np.exp(jit.normal(0, .04, len(xx))), yy, s=10, alpha=.6, color=cl, marker=mk, label=lab)
ax.plot([1, 500], [1, 500], "k--", lw=.8, label="asks for exactly what is needed")
ax.set(xscale="log", yscale="log", xlim=(.8, 80), ylim=(1, 500),
       xlabel="history actually needed for one-action control to be stable",
       ylabel="history the certificate asks for", title="The certificates are safe but cautious")
ax.legend(fontsize=7.5)
save(fig, "conservatism")

# Theorem 1, time-domain view: actual effect of the worst one-step extra input v vs the promised limit.
import sys as _sys
_sys.path.insert(0, str(ROOT))
from stress_test import certificates as _cert, linear_loops as _ll
from stress_test.bounds import random_loop as _rl, spectral as _sp
_rng = np.random.default_rng(3)
_picks = []
while len(_picks) < 6:
    _s = _rl(_rng)
    A_, B_, K_, F_ = _s["A"], _s["B"], _s["K"], _s["F"]
    _rho = max(_sp(A_), _sp(F_)) + .02
    if _rho >= 1:
        continue
    _C = max(_cert.transient_constants(A_, _rho), _cert.transient_constants(A_, _rho, B=B_), _cert.transient_constants(F_, _rho))
    _L = np.linalg.norm(K_, 2)
    _ell = [1, 1, 3, 1, 5, 2][len(_picks)]
    _h = next((h for h in range(1, 400) if _cert.delay_gain(h, _ell, _C, _L, _rho) < 1), None)
    if _h is None or _h > 120:
        continue
    _lam, _Cb, _rate = _cert.transient(_h, _ell, _C, _L, _rho)
    _act = np.max(np.array(_ll.impulse_norms(A_, B_, K_, F_, _h, _ell, 120)), axis=0)
    _picks.append((_s["n"], _h, _ell, _lam, _act, _Cb * _rate ** np.arange(120)))
fig, ax = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained", sharex=True)
for a_, (n_, h_, l_, lam_, act_, lim_) in zip(ax.flat, _picks):
    t_ = np.arange(1, 121)
    a_.fill_between(t_, act_, lim_, color="#2ca02c", alpha=.12)
    a_.semilogy(t_, lim_, "--", color="k", lw=1.2, label="theorem's limit")
    a_.semilogy(t_, act_, color="#d62728", lw=1.6, label="actual effect (worst direction)")
    a_.set(title=f"{n_} states, history {h_}, {l_} action{'s' if l_ > 1 else ''}/plan, $\\Lambda$={lam_:.2f}", )
    a_.title.set_fontsize(9.5)
    a_.grid(alpha=.2)
for a_ in ax[1]:
    a_.set_xlabel("steps after the extra input $v$")
for a_ in ax[:, 0]:
    a_.set_ylabel("gap between the two runs")
ax[0, 0].legend(fontsize=8)
save(fig, "thm1_time")
