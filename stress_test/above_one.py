"""What happens when the certificate fails (Lambda_{1/2} > 1)?

Same random systems as bounds.main_bounds (seed 1), plus systems whose controller makes the
simulated loop sign-alternating (F = -f I), where a stale state can destabilise the loop.
For every (h, l) *below* the first certified history we record the exact per-action
spectral radius and the worst growth of a one-time kick over 300 actions.
"""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stress_test import certificates as cert
from stress_test import linear_loops as ll
from stress_test.bounds import random_loop, rand_stable, spectral

OUT = ROOT / "stress_test" / "results" / "above_one"
ELLS = (1, 2, 3, 5, 8, 13)
OUTFILE = "above_one_all.csv"


def systems():
    rng = np.random.default_rng(1)
    for sid in range(150):
        s = random_loop(rng)
        yield "random", sid, s["A"], s["B"], s["K"], s["F"]
    rng = np.random.default_rng(11)
    for sid in range(150):
        n = int(rng.integers(1, 5))
        A = rand_stable(rng, n, rng.uniform(.5, .95), float(rng.choice((0., .3))))
        F = -rng.uniform(.6, .95) * np.eye(n)
        yield "alternating", sid, A, np.eye(n), F - A, F


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for family, sid, A, B, K, F in systems():
        rho = max(spectral(A), spectral(F)) + .02
        if rho >= 1:
            continue
        C = max(cert.transient_constants(A, rho), cert.transient_constants(A, rho, B=B),
                cert.transient_constants(F, rho))
        L = np.linalg.norm(K, 2)
        for ell in ELLS:
            h0 = next(h for h in range(1, 100000) if cert.delay_gain(h, ell, C, L, rho) < 1)
            # every uncertified history up to 100, then every 10th up to the first certified one
            hs = sorted(set(range(1, min(h0, 101))) | set(range(110, h0, 10)) | {h0})
            for h in hs:
                lam = cert.delay_gain(h, ell, C, L, rho)
                rate = ll.spectral_rate(A, B, K, F, h, ell)
                growth = float(np.max(ll.impulse_norms(A, B, K, F, h, 1, 300)[0])) if ell == 1 else float("nan")
                rows.append(dict(family=family, system=sid, n=len(A), h=h, ell=ell, Lambda=lam,
                                 certified=lam < 1, rate=rate, unstable=rate >= 1,
                                 worst_growth=growth / np.linalg.norm(B, 2)))
        print(family, sid, len(rows), flush=True)
    with (OUT / OUTFILE).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
