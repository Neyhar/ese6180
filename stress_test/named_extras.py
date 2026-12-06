"""Theorems 2, 3 and 5 on the named systems (see named_examples.py)."""
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stress_test import certificates as cert
from stress_test import linear_loops as ll
from stress_test.named_examples import pitfalls, ex737, f737, OUT

STEPS = 300
rows = []

# Theorem 2: worst starting history (upper bound) at certified settings of Ex 7.37.
s = ex737()
for h in (61, 64, 80, 100):
    for ell in (1, 2, 4, 16):
        lam, Cb, rate = cert.transient(h, ell, s["C"], s["L"], s["rho"])
        if Cb is None:
            continue
        arr = ll.window_array(s["A"], s["B"], s["K"], s["F"], h, ell, STEPS)
        t = np.arange(STEPS)
        up = float((np.linalg.norm(arr, 2, axis=(-2, -1)).sum(1) / (Cb * rate ** (t + 1))).max())
        rows.append(dict(theorem=2, system="ex737", h=h, ell=ell, Lambda=lam, ratio=up))

# Theorem 3: model-matched certificate. Pitfalls: exact model (M = 0).
p = pitfalls()
A, K, F = p["A"], p["K"], p["F"]
rA = max(abs(np.linalg.eigvals(A))) + .01
rF = max(abs(np.linalg.eigvals(F))) + .01
CA, CB, CF = cert.transient_constants(A, rA), cert.transient_constants(A, rA), cert.transient_constants(F, rF)
lam = max(rA, rF) + .5 * (1 - max(rA, rF))
first = None
for h in range(2, 121):
    for ell in (1, 2, 4, 16):
        g, Cb = cert.model_transient(h, ell, lam, CA, CB, CF, rA, rF, np.linalg.norm(K, 2))
        if Cb is None:
            continue
        first = first or (h if ell == 1 else None)
        if h in (first or 0, (first or 0) + 2, (first or 0) + 10, 60, 120) or h == first:
            imp = ll.impulse_norms(A, np.eye(2), K, F, h, ell, STEPS)
            r = max(float(np.max(x / (Cb * lam ** np.arange(STEPS)))) for x in imp)
            rows.append(dict(theorem=3, system="pitfalls", h=h, ell=ell, Lambda=g, ratio=r))
print("Pitfalls model-matched: first certified one-action h =", first, "lambda", lam, "C_A", CA, "C_F", CF)
# Ex 7.37: the plant differs from the simulator by Delta(x) = 2.4 x2 in the actuated row.
print("Ex 7.37 model-matched: M_x = 2.4, floor C_A M_x/(lambda(1-q_A)) > 1 -> never certified")

# Theorem 5: sensor noise on Ex 7.37 (linear and sine), reconstruction x = (y_s, y_{s+1} - .5 y_s).
def run(h, sigma, sine, rng, trials=200, steps=STEPS):
    x = .3 * rng.normal(size=(trials, 2))
    past = [x]
    for _ in range(h - 1):                      # a genuine uncontrolled past trajectory
        x = f737(x, sine)
        past.append(x)
    xs = [x.copy(), x.copy()]
    hist = [list(past), list(past)]
    noise = [None, sigma * rng.normal(size=(trials, steps + h + 2))]
    worst, eps_max = 0., 0.
    forcing = np.zeros((trials, steps))
    lam_, Cb, rate = cert.transient(h, 1, s["C"], s["L"], s["rho"])
    gaps = []
    for t in range(steps):
        cmds = []
        for i in (0, 1):
            old, nxt = hist[i][-h], hist[i][-h + 1] if h > 1 else hist[i][-1]
            y0, y1 = old[:, 0].copy(), nxt[:, 0].copy()
            if i == 1:
                y0 += noise[1][:, t]; y1 += noise[1][:, t + 1]
            est = np.stack((y0, y1 - .5 * y0 - (.1 * np.sin(y0) if False else 0)), 1)
            true = old
            if i == 1:
                e = np.linalg.norm(est - true, axis=1); forcing[:, t] = s["L"] * s["C"] * s["rho"] ** (h - 1) * e
                eps_max = max(eps_max, e.max())
            z = est
            for _ in range(h - 1):
                z = f737(z, sine)
            cmds.append(2.4 * z[:, 1])
        for i in (0, 1):
            xs[i] = f737(xs[i], sine) + np.stack((0 * cmds[i], cmds[i]), 1)
            hist[i].append(xs[i])
        gap = np.linalg.norm(xs[1] - xs[0], axis=1)
        bound = Cb * (forcing[:, :t + 1] @ rate ** np.arange(t, -1, -1))
        worst = max(worst, float(np.max(gap / np.maximum(bound, 1e-300))))
    return worst, eps_max

rng = np.random.default_rng(5)
for sine in (False, True):
    for h in (61, 80):
        for sigma in (1e-4, 1e-2):
            w, e = run(h, sigma, sine, rng)
            rows.append(dict(theorem=5, system="ex737_sine" if sine else "ex737", h=h, ell=1, Lambda=sigma, ratio=w,
                             eps=e))
with (OUT / "extras.csv").open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["theorem", "system", "h", "ell", "Lambda", "ratio", "eps"])
    wr.writeheader(); wr.writerows(rows)
for r in rows:
    print(r)
