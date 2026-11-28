"""Figures for the stress-test report (midterm chart style: plain labels, log scales, legends)."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "stress_test" / "results"
FIG = ROOT / "stress_test" / "report" / "figures"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 8})
ELL_COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 8: "#9467bd", 16: "#8c564b"}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=160)
    plt.close(fig)


def f(x):
    return float(x) if x not in ("", None) else np.nan


# ------------------------------------------------------------------------- chunk gap

def oracle_figure():
    rows = read(RES / "chunk_gap" / "oracle_rates.csv")
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.8), layout="constrained", sharey="row")
    for r_i, (case, title) in enumerate((("deadbeat_linear_0.62", "Deadbeat expert"),
                                         ("alternating_linear_0.62", "Sign-alternating expert"))):
        for c_i, n in enumerate((2, 4, 8, 16)):
            ax = axes[r_i, c_i]
            for ell, col in ELL_COLORS.items():
                pts = sorted((int(r["h"]), f(r["rate"])) for r in rows
                             if r["case"] == case and int(r["n"]) == n and int(r["ell"]) == ell and int(r["h"]) >= n)
                if pts:
                    ax.plot(*zip(*pts), color=col, lw=1.3, label=f"{ell} action{'s' if ell > 1 else ''}")
            ax.axhline(1, color="k", ls="--", lw=.8)
            ax.set_title(f"{title} · {n} states")
            ax.set_xlabel("Context: past and current readings")
            ax.grid(alpha=.2)
            if c_i == 0:
                ax.set_ylabel("Per-action spectral radius")
    axes[1, 0].legend(ncol=2, title="Actions before replanning")
    fig.suptitle("Exact stale-state roll-forward with a perfect model ($s=0.62$): "
                 "above the dashed line, a disturbance grows", fontsize=12)
    save(fig, "oracle_rates")


def median_by(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return groups


def gap_figure(learner, case, probe, name, title, h_min_label):
    rows = [r for r in read(RES / "chunk_gap" / "metrics.csv")
            if r["learner"] == learner and r["case"] == case and r["probe"] == probe]
    groups = median_by(rows, lambda r: (int(r["n"]), int(r["h"]), int(r["ell"])))
    dims = sorted({k[0] for k in groups})
    fig, axes = plt.subplots(2, len(dims), figsize=(3.1 * len(dims), 5.8), layout="constrained")
    for c_i, n in enumerate(dims):
        for ell, col in ELL_COLORS.items():
            keys = sorted(k for k in groups if k[0] == n and k[2] == ell)
            hs = [k[1] for k in keys]
            rate = [np.median([f(r["rate"]) for r in groups[k]]) for k in keys]
            mse = [np.median([f(r["tracking_mse"]) for r in groups[k]]) for k in keys]
            axes[0, c_i].plot(hs, rate, "o-", ms=2.5, color=col, lw=1.2, label=f"{ell}")
            mse = np.where(np.isfinite(mse), mse, np.nan)
            axes[1, c_i].plot(hs, np.clip(mse, None, 1e6), "o-", ms=2.5, color=col, lw=1.2)
        zero = np.median([f(r["zero_mse"]) for r in rows if int(r["n"]) == n])
        axes[1, c_i].axhline(zero, color="k", ls=":", lw=1, label="Zero action")
        axes[0, c_i].axhline(1, color="k", ls="--", lw=.8)
        axes[0, c_i].axvline(n, color="gray", ls=":", lw=.8)
        axes[1, c_i].axvline(n, color="gray", ls=":", lw=.8)
        axes[1, c_i].set_yscale("log")
        for ax in axes[:, c_i]:
            ax.set_xscale("log", base=2)
            ax.grid(alpha=.2)
            ax.set_xlabel("Context: past and current readings")
        axes[0, c_i].set_title(f"{n} states")
    axes[0, 0].set_ylabel("Per-action spectral radius")
    axes[1, 0].set_ylabel("Expert-tracking MSE (median of 5 seeds)")
    axes[0, 0].legend(title="Actions before replanning", ncol=2)
    axes[1, 0].legend()
    fig.suptitle(title + f"  ·  dotted vertical line: {h_min_label}", fontsize=11.5)
    save(fig, name)


def chunk_gap_table():
    """Per (learner, case, probe, n): contexts where one action is unstable in the median fit,
    shortest stabilising chunk there, and first context from which one action stays stable."""
    rows = read(RES / "chunk_gap" / "metrics.csv")
    out = []
    groups = median_by(rows, lambda r: (r["learner"], r["case"], r["probe"], int(r["n"])))
    for key, sel in sorted(groups.items()):
        by = median_by(sel, lambda r: (int(r["h"]), int(r["ell"])))
        rate = {k: max(f(r["rate"]) for r in v) for k, v in by.items()}        # worst seed
        hs = sorted({k[0] for k in rate})
        unstable = [h for h in hs if rate[h, 1] >= 1]
        chunk_fix = {h: next((e for e in (2, 3, 4, 8, 16) if rate[h, e] < 1), None) for h in unstable}
        stable_from = next((h for i, h in enumerate(hs) if all(rate[g, 1] < 1 for g in hs[i:])), None)
        lam = [f(r["lambda_half"]) for r in sel if r["learner"] == "planner" and int(r["ell"]) == 1]
        cert_from = None
        if key[0] == "planner":
            cert_h = sorted({int(r["h"]) for r in sel if int(r["ell"]) == 1 and r["lambda_half"] != ""
                             and f(r["lambda_half"]) < 1})
            cert_from = cert_h[0] if cert_h else None
        out.append(dict(learner=key[0], case=key[1], probe=key[2], n=key[3], unstable_one_action=unstable,
                        chunk_that_fixes=chunk_fix, one_action_stable_from=stable_from,
                        certified_one_action_from=cert_from, rho=np.median([f(r["rho"]) for r in sel]),
                        assumptions=all(r["assumptions"] == "True" for r in sel)))
    with open(RES / "chunk_gap" / "gap_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    return out


def pulse_figure():
    """Same learner and seed, three cells: (short h, 1), (short h, chunk), (long h, 1)."""
    from stress_test import chunk_gap as cg
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    specs = [
        ("planner", "alternating", False, .62, 4, .05,
         [(4, 1), (4, 3), (16, 1)], "Fitted model planner · sign-alternating expert · $s=0.62$ · 4 states"),
        ("direct", "deadbeat", False, 1.0, 8, .05,
         [(7, 1), (7, 16), (8, 1)], "Direct learner · deadbeat expert · unscaled plant $s=1$ · 8 states"),
    ]
    summary = []
    for ax, (learner, ename, sine, scale, n, probe, cells, title), T in zip(axes, specs, (200, 600)):
        A, K, eps, basis, F, _ = cg.system(n, ename, sine, scale)
        data, applied, times, targets, m = cg.train(n, A, K, eps, basis, F, 1118, probe, 65)
        obs = cg.reconstruct_map(A)
        zero_start = cg.histories(F, K, A, eps, pulse=True)
        for (h, ell), col in zip(cells, ("#1f77b4", "#ff7f0e", "#2ca02c")):
            kw = dict(weights=cg.fit_direct(data, applied, times, targets, h)) if learner == "direct" else \
                dict(model=m, observer=obs)
            pulsed = cg.deploy(A, K, eps, zero_start, h, ell, pulse=True, steps=T, **kw)
            nominal = cg.deploy(A, K, eps, zero_start, h, ell, steps=T, **kw)
            with np.errstate(over="ignore", invalid="ignore"):
                d = np.linalg.norm(pulsed[0] - nominal[0], axis=1)
            d = np.where(np.isfinite(d), d, np.nan)
            ax.semilogy(np.arange(1, T + 1), d, color=col, lw=1.4,
                        label=f"context {h}, {ell} action{'s' if ell > 1 else ''} before replanning")
            summary.append(dict(learner=learner, n=n, h=h, ell=ell, end=float(d[-1]), peak=float(np.nanmax(d))))
        ax.set_title(title)
        ax.set_xlabel("Actions after a one-time extra input of 0.02 on $x_1$")
        ax.set_ylabel("State difference $\\|x_t-x'_t\\|_2$")
        ax.grid(alpha=.2)
        ax.legend()
    save(fig, "pulse_cells")
    return summary


# ------------------------------------------------------------------------- theorem bounds

def bounds_figure():
    B = RES / "bounds"
    main = read(B / "main_bounds.csv")
    model = read(B / "model_bounds.csv")
    nl = read(B / "nonlinear.csv")
    he = read(B / "hard_example_worst_case.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    ax = axes[0]
    for rows, lab, col, mk in ((main, "Delay-aware theorem (random loops)", "#1f77b4", "o"),
                               (model, "Model-matched theorem (random loops)", "#ff7f0e", "s"),
                               (he, "Hard-example fitted planner", "#2ca02c", "^")):
        lamkey = "Lambda" if "Lambda" in rows[0] else "Lambda2"
        x = [f(r[lamkey]) for r in rows]
        y = [max(f(r["impulse_ratio"]), f(r["window_upper_ratio"])) for r in rows]
        ax.scatter(x, y, s=7, alpha=.45, color=col, marker=mk, label=lab)
    ax.axhline(1, color="k", ls="--", lw=.8)
    ax.set(xlabel="Certificate value $\\Lambda$ (setting certified when $<1$)",
           ylabel="Worst-case response / theorem bound", title="Exact worst case over directions, phases, windows")
    ax.legend(loc="lower left")
    ax.grid(alpha=.2)
    ax = axes[1]
    for rows, lab, col in ((main, "Delay-aware", "#1f77b4"), (model, "Model-matched", "#ff7f0e")):
        late = [f(r["impulse_ratio_after_first"]) for r in rows]
        ax.hist(late, bins=np.linspace(0, 1, 41), alpha=.6, color=col, label=lab)
    ax.set(xlabel="Impulse response / bound, excluding the first step", ylabel="Certified settings",
           title="How close the bound gets after the first step")
    ax.legend()
    ax.grid(alpha=.2)
    ax = axes[2]
    for m in sorted({f(r["m"]) for r in nl}):
        sel = [r for r in nl if f(r["m"]) == m]
        ax.scatter([f(r["Lambda_loc"]) for r in sel], [f(r["worst_ratio"]) for r in sel], s=10,
                   label=f"remainder scale {m:g}")
    ax.axhline(1, color="k", ls="--", lw=.8)
    ax.set(xlabel="$\\Lambda_{\\mathrm{loc}}$", ylabel="Largest error / bound over trials",
           title="Nonlinear theorem (random search)")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "bound_ratios")


def conservatism_figure():
    rows = read(RES / "bounds" / "conservatism.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    ax = axes[0]
    for key, lab, col, mk in (("cert_half_from", "$\\Lambda_{1/2}<1$ (rate $\\sqrt{\\rho}$)", "#1f77b4", "o"),
                              ("cert_any_rate_from", "$\\Lambda_{1}<1$ (some rate)", "#ff7f0e", "s"),
                              ("cert_model_from", "$\\Lambda''<1$ (model-matched)", "#2ca02c", "^")):
        pts = [(f(r["exact_stable_from"]), f(r[key])) for r in rows if r["exact_stable_from"] and r[key]]
        x, y = zip(*pts)
        ax.scatter(np.array(x) * np.exp(np.random.default_rng(0).normal(0, .04, len(x))), y, s=10, alpha=.6,
                   color=col, marker=mk, label=lab)
    lim = [1, 500]
    ax.plot(lim, lim, "k--", lw=.8, label="certificate = exact threshold")
    ax.set(xscale="log", yscale="log", xlim=(.8, 80), ylim=lim,
           xlabel="Exact: one action stable from this context on", ylabel="Certified from this context on",
           title="One-action replanning: certified vs exact context")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=.2)
    ax = axes[1]
    sel = [r for r in rows if r["certified_rate_h60"]]
    ax.scatter([f(r["true_rate_h60"]) for r in sel], [f(r["certified_rate_h60"]) for r in sel], s=10)
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set(xlabel="Exact per-action rate at context 60", ylabel="Best certified rate $\\lambda^*$ at context 60",
           title="Certified rate vs exact rate", xlim=(0, 1.02), ylim=(0, 1.02))
    ax.grid(alpha=.2)
    save(fig, "conservatism")


def noise_figure():
    rows = read(RES / "bounds" / "reconstruction_noise.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    for sigma, col in zip((1e-6, 1e-4, 1e-2), ("#1f77b4", "#ff7f0e", "#2ca02c")):
        sel = sorted([r for r in rows if f(r["sigma"]) == sigma and r["case"] == "pass" and r["sine"] == "False"],
                     key=lambda r: int(r["n"]))
        axes[0].semilogy([int(r["n"]) for r in sel], [f(r["max_reconstruction_error"]) for r in sel], "o-",
                         color=col, label=f"sensor noise sd {sigma:g}")
        axes[1].semilogy([int(r["n"]) for r in sel], [f(r["max_ratio"]) for r in sel], "o-", color=col)
    axes[0].set(xlabel="States", ylabel="Largest realised reconstruction error",
                title="Reconstruction error grows with the observability inverse")
    axes[1].axhline(1, color="k", ls="--", lw=.8)
    axes[1].set(xlabel="States", ylabel="Response / bound (Theorem 'bounded errors')",
                title="Bound with realised errors as inputs")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16], labels=["2", "4", "8", "16"])
        ax.grid(alpha=.2)
    axes[0].legend()
    save(fig, "reconstruction_noise")


def main():
    oracle_figure()
    gap_figure("planner", "alternating_linear_0.62", "probe", "planner_gap",
               "Fitted model planner · sign-alternating expert · $s=0.62$ · probe training",
               "reconstruction needs $n$ readings")
    gap_figure("direct", "deadbeat_linear_1.0", "probe", "direct_gap_deadbeat",
               "Direct learner · deadbeat expert · unscaled plant $s=1$ · probe training", "context $= n$")
    gap_figure("direct", "alternating_linear_1.0", "noiseless", "direct_gap_alternating_noiseless",
               "Direct learner · sign-alternating expert · unscaled plant $s=1$ · noiseless training",
               "context $= n$")
    gap_figure("direct", "alternating_linear_0.62", "probe", "direct_scaled",
               "Direct learner · sign-alternating expert · $s=0.62$ · probe training", "context $= n$")
    chunk_gap_table()
    pulse_figure()
    bounds_figure()
    conservatism_figure()
    noise_figure()


if __name__ == "__main__":
    main()
