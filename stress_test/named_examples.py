"""Theorem 1 on two named, hand-checkable 2-state systems.

pitfalls  Definition 4.1 hard pair (mu = 0.125, as in pitfalls/coupled/system.py):
          A1 = [[1.125, .1875], [-.1875, .75]], B = I, sensor y = x2, expert K1,
          expert loop F = A1 + K1 = diag(0, .75); exact model.
ex737     Example 7.37 of the course notes (final-report/main.tex):
          x+ = [.5 x1 + x2, .5 x2 + .1 phi(x1)] + (0, 1) u, sensor y = x1,
          policy u = 2.4 x2, simulator f(x) + B(u - 2.4 x2) so the simulated loop is f.
          phi(a) = a (linear) or sin(a).

Constants. In the weighted norm |W x| with W = diag(1, sqrt(10)), every Jacobian of the
Example 7.37 map has norm <= .5 + 1/sqrt(10) (= rho), for linear and sine alike, so
C = cond(W) = sqrt(10) is a rigorous Euclidean constant. For the Pitfalls pair C is the
sup of ||M^k|| / rho^k (Jordan block at 15/16).
"""
import csv
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stress_test import certificates as cert
from stress_test import linear_loops as ll

OUT = ROOT / "stress_test" / "results" / "named"
H_MAX, ELLS, STEPS = 120, (1, 2, 3, 4, 6, 8, 12, 16), 300
S10 = math.sqrt(10)


def pitfalls():
    mu = .125
    c = 1.5 * mu
    A = np.array([[1 + mu, c], [-c, 1 - 2 * mu]])
    K = np.array([[-(1 + mu), -c], [c, 0]])
    F = A + K
    rho = max(abs(np.linalg.eigvals(A)).max(), abs(np.linalg.eigvals(F)).max()) + .02
    C = max(cert.transient_constants(A, rho), cert.transient_constants(F, rho))
    return dict(name="Pitfalls hard pair", A=A, B=np.eye(2), K=K, F=F, C=C, rho=rho, L=np.linalg.norm(K, 2))


def ex737():
    A = np.array([[.5, 1.], [.1, .5]])
    B = np.array([[0.], [1.]])
    K = np.array([[0., 2.4]])
    rho = .5 + 1 / S10 + .01
    return dict(name="Example 7.37 (linear)", A=A, B=B, K=K, F=A, C=S10, rho=rho, L=2.4)


def sweep(sys_):
    rows = []
    for h in range(2, H_MAX + 1):
        for ell in ELLS:
            lam, Cb, rate = cert.transient(h, ell, sys_["C"], sys_["L"], sys_["rho"])
            rows.append(dict(system=sys_["name"], h=h, ell=ell, Lambda=lam, certified=lam < 1,
                             spectral=ll.spectral_rate(sys_["A"], sys_["B"], sys_["K"], sys_["F"], h, ell),
                             Cbar=Cb or "", lam_rate=rate))
    return rows


def worst_ratio(sys_, h, ell):
    lam, Cb, rate = cert.transient(h, ell, sys_["C"], sys_["L"], sys_["rho"])
    t = np.arange(STEPS)
    imp = ll.impulse_norms(sys_["A"], sys_["B"], sys_["K"], sys_["F"], h, ell, STEPS)
    return max(float(np.max(x / (Cb * rate ** t))) for x in imp)


# ------------------------------------------------------------------ sine plant (nonlinear)

def f737(x, sine):
    phi = np.sin(x[..., 0]) if sine else x[..., 0]
    return np.stack((.5 * x[..., 0] + x[..., 1], .5 * x[..., 1] + .1 * phi), -1)


def run737(x_hist, h, ell, kick, sine, steps=STEPS):
    """x_hist: (trials, h, 2) true states x_{-h+1..0}. Exact reconstruction (from y and u)."""
    hist = list(np.moveaxis(x_hist, 1, 0))
    x = hist[-1].copy()
    traj, plan = [], None
    for t in range(steps):
        k = t % ell
        if k == 0:
            z = hist[-h]
            for _ in range(h - 1):
                z = f737(z, sine)
            plan = []
            for _ in range(ell):
                plan.append(2.4 * z[..., 1])
                z = f737(z, sine)
        u = plan[k] + kick[:, t]
        x = f737(x, sine) + np.stack((0 * u, u), -1)
        hist.append(x)
        traj.append(x)
    return np.stack(traj, 1)


def sine_checks(rng, trials=400):
    """Two runs with random histories (|dx_s| <= zeta) and kicks; error / bound for certified settings,
    and growth for uncertified ones."""
    rows = []
    sys_ = ex737()
    for h in (2, 3, 4, 6, 8, 11, 12, 16, 24, 40, 62, 64, 80, 100):
        for ell in (1, 2, 4, 16):
            lam, Cb, rate = cert.transient(h, ell, sys_["C"], sys_["L"], sys_["rho"])
            base = rng.normal(size=(trials, h, 2)) * rng.uniform(0, 2, (trials, 1, 1))
            d = rng.normal(size=(trials, h, 2))
            d *= rng.uniform(0, .5, (trials, 1, 1)) / np.linalg.norm(d, axis=2, keepdims=True).max(1, keepdims=True)
            kick = np.zeros((trials, STEPS))
            kick[:, 0] = rng.normal(0, .3, trials)
            with np.errstate(over="ignore", invalid="ignore"):
                a = run737(base, h, ell, np.zeros_like(kick), True)
                b = run737(base + d, h, ell, kick, True)
                gap = np.linalg.norm(a - b, axis=2)
            zeta = np.linalg.norm(d, axis=2).max(1)
            ratio = ""
            if Cb is not None:
                t = np.arange(1, STEPS + 1)
                bound = Cb * rate ** t * zeta[:, None] + Cb * rate ** (t - 1) * np.abs(kick[:, :1])
                ratio = float(np.nanmax(gap / bound))
            fin = np.where(np.isfinite(gap), gap, np.inf)
            with np.errstate(over="ignore", invalid="ignore"):
                small = run737(.05 * rng.normal(size=(trials, h, 2)), h, ell, np.zeros_like(kick), True)
            end = np.linalg.norm(small[:, -1], axis=1)
            rows.append(dict(h=h, ell=ell, Lambda=lam, certified=lam < 1, max_ratio=ratio,
                             returns_to_origin=float(np.mean(end < 1e-3)),
                             resting_distance_median=float(np.median(end)),
                             final_gap_median=float(np.median(fin[:, -1])),
                             diverged=float(np.mean(~np.isfinite(gap[:, -1]) | (gap[:, -1] > 1e3)))))
    return rows


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for sys_ in (pitfalls(), ex737()):
        rows = sweep(sys_)
        write(f"{'pitfalls' if 'Pitfalls' in sys_['name'] else 'ex737'}_sweep.csv", rows)
        one = [r for r in rows if r["ell"] == 1]
        unstable1 = [r["h"] for r in one if r["spectral"] >= 1]
        stable_from = next((r["h"] for i, r in enumerate(one) if all(s["spectral"] < 1 for s in one[i:])), None)
        cert_from = next((r["h"] for r in one if r["certified"]), None)
        cert_rows = [r for r in rows if r["certified"]]
        wr = max((worst_ratio(sys_, r["h"], r["ell"]) for r in cert_rows[::3]), default=None)
        summary.append(dict(system=sys_["name"], C=sys_["C"], rho=sys_["rho"], L=sys_["L"],
                            one_action_unstable_at=unstable1[:5] + (["..."] if len(unstable1) > 5 else []),
                            one_action_stable_from=stable_from, certified_one_action_from=cert_from,
                            certified_settings=len(cert_rows),
                            unstable_certified=sum(r["spectral"] >= 1 for r in cert_rows),
                            unstable_uncertified=sum(r["spectral"] >= 1 for r in rows if not r["certified"]),
                            uncertified=sum(not r["certified"] for r in rows), worst_ratio=wr))
    write("sine_checks.csv", sine_checks(np.random.default_rng(737)))
    write("summary.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
