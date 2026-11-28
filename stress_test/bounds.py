"""Stress tests of the stale-state roll-forward theorems.

audit()         reproduce every number the note states and check its structural claims
main_bounds()   exact worst-case checks of the delay-aware theorem (Thm 1 / E-delta-ISS)
model_bounds()  exact worst-case checks of the model-matched theorem (Lambda'')
nonlinear()     randomized adversarial checks of the nonlinear model-matched theorem
conservatism()  certified vs exact stability thresholds and rates
hard_example()  the fitted planner of final simulations/hard_example.py: exact worst-case
                ratio, Corollary 'trajectory error', and Theorem 'bounded errors' with sensor noise
"""
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stress_test import certificates as cert
from stress_test import linear_loops as ll

OUT = ROOT / "stress_test" / "results" / "bounds"
STEPS = 300
T0 = time.time()


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def rand_stable(rng, n, radius, nonnormal):
    """Random real matrix with spectral radius `radius` and tunable non-normality."""
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    T = np.diag(rng.uniform(-radius, radius, n))
    T[0, 0] = radius * rng.choice((-1, 1))
    T += np.triu(rng.normal(size=(n, n)) * nonnormal, 1)
    M = Q @ T @ Q.T
    return M * radius / max(abs(np.linalg.eigvals(M)))


def spectral(M):
    return float(max(abs(np.linalg.eigvals(M))))


# ------------------------------------------------------------------------------------ audit

def audit():
    rows = []

    def claim(name, stated, computed, ok):
        rows.append(dict(claim=name, stated=str(stated), computed=str(computed), holds=bool(ok)))

    q_grid = (.3, .6, .9, .97, .995)
    err = max(abs(cert.gamma(h, e, q) - cert.gamma_brute(h, e, q, terms=h // e + 20000))
              for h in range(1, 120, 3) for e in range(1, 60, 4) for q in q_grid)
    claim("Gamma closed form equals brute-force sum", "exact", f"max abs diff {err:.1e}", err < 1e-9)

    def sigma_brute(h, ell, q, M=3000):
        best = 0.
        for t in range(1, M):
            # t - s + D_s with s = m l + k and D_s = h - 1 + k equals (t - m l) + h - 1
            s = sum(q ** (t - m * ell + h - 1) for m in range(t // ell + 1) for k in range(ell)
                    if m * ell + k < t)
            best = max(best, s)
        return best
    errs = [abs(cert.sigma_bar(h, e, q) - sigma_brute(h, e, q, 400)) / cert.sigma_bar(h, e, q)
            for h in (1, 3, 8) for e in (1, 2, 5) for q in (.5, .8)]
    claim("Sigma_bar equals sup over t of the transient sum", "exact", f"max rel diff {max(errs):.1e}",
          max(errs) < 1e-6)

    C, L, rho = 1.5, 3., .9
    h1 = cert.h_one(C, L, rho)
    first = next(h for h in range(1, 500) if cert.delay_gain(h, 1, C, L, rho) < 1)
    claim("h_1 = 95 for rho=.9, C=1.5, L=3, alpha=1/2", 95, f"h_1={h1:.2f}, first certified h={first}",
          first == 95)
    table = {1: 131, 20: 128, 40: 123, 60: 58, 80: 35, 90: 11, 94: 3, 95: 1}
    got = {h: cert.ell_min(h, C, L, rho) for h in table}
    claim("l_min(h) table", table, got, got == table)
    rates = {42: .998, 60: .972, 95: .949, 150: .933, 300: .918, 1000: .906}
    got = {h: cert.best_rate(h, 1, C, L, rho) for h in rates}
    ok = all(got[h] is not None and abs(got[h] - v) < 6e-4 for h, v in rates.items())
    claim("lambda*(h) table", rates, {h: None if v is None else round(v, 4) for h, v in got.items()}, ok)
    first_any = next(h for h in range(1, 500) if cert.delay_gain(h, 1, C, L, rho, 1.) < 1)
    claim("No exponential rate certified for h <= 40 (Remark 'best certified rate')", "first h = 41",
          f"first h = {first_any}", first_any == 41)
    claim("'Certifying some rate needs only h > 41' (illustration paragraph)", "first h = 42",
          f"first h = {first_any}; Lambda_1(41,1) = {cert.delay_gain(41, 1, C, L, rho, 1.):.4f}",
          first_any == 42)
    saw = {e: cert.delay_gain(60, e, C, L, rho) < 1 for e in range(56, 70)}
    ok = saw[58] and not any(saw[e] for e in range(60, 68))
    claim("Sawtooth: h=60 certifies l=58 but not l=60..67", "58 yes, 60-67 no",
          {e: v for e, v in saw.items()}, ok)

    # Monotonicity (Corollary 'monotonicity in context') and alpha-monotonicity (Remark).
    bad_h = bad_a = 0
    rng = np.random.default_rng(0)
    for _ in range(400):
        C_, L_, rho_ = rng.uniform(1, 3), rng.uniform(.1, 5), rng.uniform(.5, .99)
        ell = int(rng.integers(1, 40))
        prev = None
        for h in range(1, 150):
            lam, Cb, _ = cert.transient(h, ell, C_, L_, rho_)
            cur = (lam, cert.sigma_bar(h, ell, math.sqrt(rho_)), Cb if Cb is not None else math.inf)
            if prev and any(c > p * (1 + 1e-12) + 1e-300 for c, p in zip(cur, prev)):
                bad_h += 1
            prev = cur
        h = int(rng.integers(1, 150))
        vals = [cert.delay_gain(h, ell, C_, L_, rho_, a) for a in np.linspace(.01, 1, 60)]
        bad_a += sum(b >= a for a, b in zip(vals, vals[1:]))
    claim("Lambda, Sigma_bar, C_bar nonincreasing in h", "always", f"{bad_h} violations in 400x149 steps",
          bad_h == 0)
    claim("Lambda_alpha strictly decreasing in alpha", "always", f"{bad_a} violations", bad_a == 0)

    # Remark 'sanity check at h=1': l_min ~ log(C^2 L / rho) / log(1/q) up to a log factor.
    pairs = [(cert.ell_min(1, C_, L_, r_), math.log(C_ * C_ * L_ / r_) / math.log(1 / math.sqrt(r_)))
             for C_, L_, r_ in ((1, 2, .9), (1.5, 3, .9), (1, 10, .95), (2, 1, .8))]
    claim("At h=1, l_min scales like log(C^2L/rho)/log(1/q) up to a log factor", "same order",
          [(a, round(b, 1)) for a, b in pairs], all(1 <= a / b < 10 for a, b in pairs))

    # Model-matched remark: Lambda'' does not vanish as l -> infinity at fixed h.
    g = [cert.model_gain(3, e, .95, 1., 1., .9, .3) for e in (1, 10, 100, 1000)]
    claim("Lambda'' keeps the partial-chunk floor as l grows (fixed h)", "does not tend to 0",
          [round(x, 4) for x in g], g[-1] > .9 * cert.model_gain(3, 10 ** 6, .95, 1., 1., .9, .3) > 0)

    # Corollary 'no chunking needed': for general l, sufficient h formula.
    viol = 0
    for C_, L_, r_ in ((1, 2, .9), (1.5, 3, .9), (2, .5, .8)):
        q = math.sqrt(r_)
        for ell in range(1, 30):
            hs = math.log(C_ * C_ * L_ * ell / (r_ * (1 - q ** ell))) / math.log(1 / q)
            h = math.floor(hs) + 1
            viol += cert.delay_gain(h, ell, C_, L_, r_) >= 1
    claim("Sufficient h for any l (Corollary 'no chunking needed')", "always certifies", f"{viol} failures",
          viol == 0)
    write("audit.csv", rows)
    return rows


# ------------------------------------------------------------------------- linear worst case

def worst_case(A, B, K, F, h, ell, Cbar, lam, steps=STEPS, restarts=3, rng=None):
    """Max over t of (exact worst response) / bound, for impulses (all phases) and windows."""
    t = np.arange(steps)
    imp = ll.impulse_norms(A, B, K, F, h, ell, steps)
    r_imp = max(float(np.max(x / (Cbar * lam ** t))) for x in imp)
    r_imp_late = max(float(np.max((x / (Cbar * lam ** t))[1:])) for x in imp)
    arr = ll.window_array(A, B, K, F, h, ell, steps)          # (steps, h, n, n)
    ups = np.linalg.norm(arr, 2, axis=(-2, -1)).sum(axis=1) / (Cbar * lam ** (t + 1))
    k = int(np.argmax(ups))
    upper, lower = ll.window_worst(list(arr[k]), restarts=restarts, rng=rng)
    return r_imp, r_imp_late, float(ups.max()), lower / (Cbar * lam ** (k + 1))


def random_loop(rng):
    n = int(rng.integers(1, 5))
    nonnormal = float(rng.choice((0., .3, 1.)))
    A = rand_stable(rng, n, rng.uniform(.3, .95), nonnormal)
    F = rand_stable(rng, n, rng.uniform(.05, .95), nonnormal)
    mismatch = float(rng.choice((0., .02, .1)))
    Ahat = A + mismatch * rng.normal(size=(n, n))
    if spectral(Ahat) >= 1:
        Ahat *= .97 / spectral(Ahat)
    B = np.eye(n) if rng.random() < .7 else np.eye(n) + .3 * rng.normal(size=(n, n))
    Bhat = np.eye(n)
    K = np.linalg.solve(Bhat, F - Ahat)
    return dict(n=n, nonnormal=nonnormal, mismatch=mismatch, A=A, B=B, Ahat=Ahat, Bhat=Bhat, K=K, F=F)


def main_bounds(systems=150, seed=1, h_cap=150, out="main_bounds.csv"):
    """Theorem 1 (with E-delta-ISS): every certified (h, l, alpha) on a grid, exact worst case."""
    rng = np.random.default_rng(seed)
    rows, skipped = [], 0
    for sid in range(systems):
        s = random_loop(rng)
        A, B, K, F = s["A"], s["B"], s["K"], s["F"]
        rho = max(spectral(A), spectral(F)) + .02
        if rho >= 1:
            skipped += 1
            continue
        C = max(cert.transient_constants(A, rho), cert.transient_constants(A, rho, B=B),
                cert.transient_constants(F, rho))
        L = np.linalg.norm(K, 2)
        for alpha in (.25, .5, .75):
            for ell in (1, 2, 3, 5, 8, 13):
                h0 = next((h for h in range(1, h_cap + 1) if cert.delay_gain(h, ell, C, L, rho, alpha) < 1), None)
                if h0 is None:
                    continue
                for h in sorted({h0, h0 + 3, h0 + 10}):
                    lam_, Cb, rate = cert.transient(h, ell, C, L, rho, alpha)
                    if Cb is None:   # the certified set need not be an interval in h? it is (monotone)
                        continue
                    ri, ril, ru, rl = worst_case(A, B, K, F, h, ell, Cb, rate, rng=rng)
                    rows.append(dict(system=sid, n=s["n"], nonnormal=s["nonnormal"], mismatch=s["mismatch"],
                                     B_identity=bool(np.allclose(B, np.eye(s["n"]))), C=C, rho=rho, L=L,
                                     alpha=alpha, h=h, ell=ell, Lambda=lam_, Cbar=Cb, rate=rate,
                                     impulse_ratio=ri, impulse_ratio_after_first=ril,
                                     window_upper_ratio=ru, window_lower_ratio=rl,
                                     true_rate=ll.spectral_rate(A, B, K, F, h, ell)))
        if sid % 10 == 0:
            print(f"  main_bounds system {sid}: {len(rows)} settings, {time.time() - T0:.0f}s", flush=True)
            write(out, rows)
    write(out, rows)
    return rows, skipped


def nonaligned(systems=120, seed=7):
    """Gap flagged in the note: start mid-chunk.  The pending chunk reads x_{-(h-1+k0)},
    older than the stated window, so zeta is taken over h + k0 states."""
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(systems):
        s = random_loop(rng)
        A, B, K, F = s["A"], s["B"], s["K"], s["F"]
        rho = max(spectral(A), spectral(F)) + .02
        if rho >= 1:
            continue
        C = max(cert.transient_constants(A, rho), cert.transient_constants(A, rho, B=B),
                cert.transient_constants(F, rho))
        L = np.linalg.norm(K, 2)
        n = s["n"]
        for ell in (2, 3, 5, 8):
            h = next((h for h in range(1, 600) if cert.delay_gain(h, ell, C, L, rho) < 1), None)
            if h is None:
                continue
            _, Cb, rate = cert.transient(h, ell, C, L, rho)
            P = ll.plans(K, F, h, ell)
            W = h + ell - 1
            for k0 in range(1, ell):
                used = h + k0
                eye = np.eye(n * used)
                window = [np.zeros((n, n * used)) for _ in range(W - used)] + \
                         [eye[i * n:(i + 1) * n] for i in range(used)]
                xs = ll._propagate(A, B, P, h, ell, window, k0, STEPS)
                ups = [sum(np.linalg.norm(x[:, j * n:(j + 1) * n], 2) for j in range(used)) / (Cb * rate ** (t + 1))
                       for t, x in enumerate(xs)]
                rows.append(dict(system=sid, n=n, ell=ell, h=h, phase=k0, window_upper_ratio=max(ups)))
    write("nonaligned.csv", rows)
    return rows


# --------------------------------------------------------------------------- model-matched

def model_bounds(systems=250, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(systems):
        n = int(rng.integers(1, 5))
        nonnormal = float(rng.choice((0., .3, 1.)))
        Ahat = rand_stable(rng, n, rng.uniform(.5, .97), nonnormal)
        Bhat = np.eye(n)
        F = rand_stable(rng, n, rng.uniform(.02, .9), nonnormal)
        K = F - Ahat
        M_x_scale, M_u_scale = float(rng.choice((0., .005, .02))), float(rng.choice((0., .02)))
        D = M_x_scale * rng.normal(size=(n, n))
        E = M_u_scale * rng.normal(size=(n, n))
        A, B = Ahat + D, Bhat + E
        if spectral(A) >= 1:
            continue
        M_x, M_u = np.linalg.norm(D, 2), np.linalg.norm(E, 2)
        rA, rF = spectral(Ahat) + .01, spectral(F) + .01
        if max(rA, rF) >= 1:
            continue
        CA = cert.transient_constants(Ahat, rA)
        CB = cert.transient_constants(Ahat, rA, B=Bhat)
        CF = cert.transient_constants(F, rF)
        L = np.linalg.norm(K, 2)
        top = max(rA, rF)
        for frac in (.25, .6, .9):
            lam = top + frac * (1 - top)
            for ell in (1, 2, 4, 8):
                h0 = next((h for h in range(1, 300)
                           if cert.model_gain(h, ell, lam, CA, CF, rA, rF, L, M_x, M_u) < 1), None)
                if h0 is None:
                    continue
                for h in sorted({h0, h0 + 2, h0 + 8}):
                    g, Cb = cert.model_transient(h, ell, lam, CA, CB, CF, rA, rF, L, M_x, M_u)
                    if Cb is None:
                        continue
                    ri, ril, ru, rl = worst_case(A, B, K, F, h, ell, Cb, lam, rng=rng)
                    rows.append(dict(system=sid, n=n, nonnormal=nonnormal, M_x=M_x, M_u=M_u, lam=lam,
                                     h=h, ell=ell, Lambda2=g, Cbar=Cb, impulse_ratio=ri,
                                     impulse_ratio_after_first=ril, window_upper_ratio=ru,
                                     window_lower_ratio=rl))
    write("model_bounds.csv", rows)
    return rows


# ------------------------------------------------------------------------------- nonlinear

def nonlinear(systems=120, seed=3, trials=40):
    """Theorem 'nonlinear model-matched stability' with globally Lipschitz tanh remainders.
    Two trajectories per trial: random windows (|delta| <= 1), random impulses and persistent
    perturbations; error/bound ratio maximised over time."""
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(systems):
        n = int(rng.integers(1, 4))
        Ahat = rand_stable(rng, n, rng.uniform(.5, .95), float(rng.choice((0., .3))))
        Bhat = np.eye(n)
        F0 = rand_stable(rng, n, rng.uniform(.02, .6), 0.)
        K = F0 - Ahat
        m = float(rng.choice((0., .005, .01, .02)))
        G1, G2, G3, G4 = (rng.normal(size=(n, n)) / np.sqrt(n) for _ in range(4))
        # Remainders with Lipschitz constants <= m * ||G||:
        Delta = lambda x, u: m * np.tanh(x @ G1.T) + m * np.tanh(u @ G2.T)
        nu = lambda x: m * np.tanh(x @ G3.T)
        Nsim = lambda x: m * np.tanh(x @ G4.T)
        M_x, M_u, M_pi, M_F = (m * np.linalg.norm(G, 2) for G in (G1, G2, G3, G4))
        rA, rF = spectral(Ahat) + .01, spectral(F0) + .01
        CA = cert.transient_constants(Ahat, rA)
        CB = cert.transient_constants(Ahat, rA, B=Bhat)
        CF = cert.transient_constants(F0, rF)
        if rF + CF * M_F >= 1:
            continue
        L = np.linalg.norm(K, 2)
        lam = max(rA, rF + CF * M_F) + .5 * (1 - max(rA, rF + CF * M_F))
        for ell in (1, 3):
            h = next((h for h in range(1, 200)
                      if cert.local_gain(h, ell, lam, CA, CB, CF, rA, rF, L, M_x, M_u, M_F, M_pi) < 1), None)
            if h is None:
                continue
            g = cert.local_gain(h, ell, lam, CA, CB, CF, rA, rF, L, M_x, M_u, M_F, M_pi)
            Cb = max(CA, CB + CA * M_u) / (1 - g)
            simF = lambda x: x @ F0.T + Nsim(x)
            pol = lambda x: x @ K.T + nu(x)
            worst = 0.
            for _ in range(trials):
                T = 150
                win = [rng.normal(size=(2, n)) * rng.uniform(0, 3) for _ in range(h)]
                # second trajectory: window perturbed by at most 1 in norm per state
                pert = [rng.normal(size=n) for _ in range(h)]
                pert = [p / max(1, np.linalg.norm(p)) * rng.uniform(0, 1) for p in pert]
                for i in range(h):
                    win[i][1] = win[i][0] + pert[i]
                zeta = max(np.linalg.norm(w[0] - w[1]) for w in win)
                v = np.zeros((T, 2, n))
                kind = rng.integers(3)
                if kind == 0:
                    v[int(rng.integers(0, 10)), 0] = rng.normal(size=n)
                elif kind == 1:
                    v[:, 0] = .05 * rng.normal(size=(T, n))
                states = [w.copy() for w in win]   # states[-1] is x_0, states[0] is x_{-h+1}
                xs = states[-1].copy()
                plan = None
                errs, forcing = [], []
                for t in range(T):
                    k = t % ell
                    if k == 0:
                        z = states[-h].copy()
                        for _ in range(h - 1):
                            z = simF(z)
                        plan = []
                        for _ in range(ell):
                            plan.append(pol(z))
                            z = simF(z)
                    u = plan[k] + v[t]
                    xs = xs @ Ahat.T + u @ Bhat.T + Delta(xs, u)
                    states.append(xs.copy())
                    dv = np.linalg.norm(v[t, 0] - v[t, 1])
                    forcing.append(dv)
                    e = np.linalg.norm(xs[0] - xs[1])
                    bound = Cb * lam ** (t + 1) * zeta + Cb * sum(lam ** (t - i) * forcing[i] for i in range(t + 1))
                    errs.append(e / bound if bound > 0 else 0.)
                worst = max(worst, max(errs))
            rows.append(dict(system=sid, n=n, m=m, h=h, ell=ell, Lambda_loc=g, lam=lam, worst_ratio=worst))
    write("nonlinear.csv", rows)
    return rows


# ----------------------------------------------------------------------------- conservatism

def conservatism(systems=200, seed=4):
    """Smallest h from which one-action SRF is (a) exactly stable, (b) certified by Lambda_{1/2},
    (c) certified at some rate (Lambda_1), (d) certified by Lambda'' (exact model only)."""
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(systems):
        n = int(rng.integers(1, 4))
        nonnormal = float(rng.choice((0., .3)))
        A = rand_stable(rng, n, rng.uniform(.5, .95), nonnormal)
        F = rand_stable(rng, n, rng.uniform(.05, .95), nonnormal)
        if rng.random() < .5:   # sign-alternating expert loops, where staleness can destabilise
            F = -abs(rng.uniform(.5, .95)) * np.eye(n)
        K = F - A
        B = np.eye(n)
        rho = max(spectral(A), spectral(F)) + .01
        C = max(cert.transient_constants(A, rho), cert.transient_constants(F, rho))
        L = np.linalg.norm(K, 2)
        H = 400
        rates = [ll.spectral_rate(A, B, K, F, h, 1) for h in range(1, 61)]
        stable_from = next((h for h in range(1, 61) if all(r < 1 for r in rates[h - 1:])), None)
        unstable_any = [h for h, r in enumerate(rates, 1) if r >= 1]
        half = next((h for h in range(1, H) if cert.delay_gain(h, 1, C, L, rho) < 1), None)
        some = next((h for h in range(1, H) if cert.delay_gain(h, 1, C, L, rho, 1.) < 1), None)
        rA, rF = spectral(A) + .01, spectral(F) + .01
        CA, CF = cert.transient_constants(A, rA), cert.transient_constants(F, rF)
        lam = max(rA, rF) + .5 * (1 - max(rA, rF))
        model = next((h for h in range(1, H) if cert.model_gain(h, 1, lam, CA, CF, rA, rF, L) < 1), None)
        cert_rate = cert.best_rate(60, 1, C, L, rho)
        rows.append(dict(system=sid, n=n, alternating=bool(np.allclose(F, F[0, 0] * np.eye(n)) and F[0, 0] < 0),
                         rho=rho, C=C, L=L, exact_stable_from=stable_from, unstable_contexts=len(unstable_any),
                         max_unstable_h=max(unstable_any) if unstable_any else 0,
                         cert_half_from=half, cert_any_rate_from=some, cert_model_from=model,
                         true_rate_h60=rates[59], certified_rate_h60=cert_rate))
    write("conservatism.csv", rows)
    return rows


# ------------------------------------------------------------------------------ hard example

def hard_example(seed=1118):
    """Fitted planner of the existing study (deadbeat expert, scaled plant), linear and sine.

    1. Exact worst-case (all directions, phases, windows) ratio at certified settings,
       compared with the single x_1 pulse the study used.
    2. Corollary 'trajectory error': J_traj <= L_psi Cbar / (1 - lambda) J_demo on the 40 test starts.
    3. Theorem 'bounded errors' with sensor noise: realised reconstruction errors eps_j along the
       learner's own contexts, pointwise bound against the noiseless loop.
    """
    from stress_test import chunk_gap as cg
    rows_wc, rows_traj, rows_noise = [], [], []
    for case, scale in (("pass", .59), ("fail", .62)):
        for sine in (False, True):
            for n in (2, 4, 8, 16):
                A, K, eps, basis, F, _ = cg.system(n, "deadbeat", sine, scale)
                data, applied, times, targets, m = cg.train(n, A, K, eps, basis, F, seed, .05, 65)
                rho, L = m["rho"], m["L"]
                obs = cg.reconstruct_map(A)
                for h in (40, 48, 64):
                    for ell in (1, 2, 4, 8, 16):
                        lam_, Cb, rate = cert.transient(h, ell, 1., L, rho)
                        if Cb is None:
                            continue
                        if not sine:
                            ri, ril, ru, rl = worst_case(A, np.eye(n), m["K"], m["closed"], h, ell, Cb, rate)
                            rows_wc.append(dict(case=case, n=n, h=h, ell=ell, Lambda=lam_, Cbar=Cb,
                                                impulse_ratio=ri, impulse_ratio_after_first=ril,
                                                window_upper_ratio=ru, window_lower_ratio=rl))
                        if ell != 1 or h != 40:
                            continue
                        # 2. trajectory corollary on the 40 matched test starts
                        start = cg.histories(F, K, A, eps)
                        ref = cg.deploy(A, K, eps, start, 1, 1, baseline="expert")
                        learner = cg.deploy(A, K, eps, start, h, ell, model=m, observer=obs)
                        # v_t = u*_t - SRF(z*_t) along the expert's own contexts
                        states, cmds = start
                        y = states[:, :, -1].copy()
                        u = cmds.copy()
                        x = states[:, -1].copy()
                        demo = np.zeros(len(x))
                        for t in range(cg.S.steps):
                            srf = cg.predict_from_history(y, u, h, 1, obs, cg.fit_tuple(m))[:, 0]
                            ustar = cg.expert(x, K, eps)
                            demo += np.linalg.norm(ustar - srf, axis=1)
                            x = cg.plant(x, ustar, A, eps)
                            y = np.column_stack((y, x[:, -1]))
                            u = np.concatenate((u, ustar[:, None]), axis=1)
                        jtraj = np.sum(np.abs(learner[:, :, -1] - ref[:, :, -1]), axis=1)
                        factor = Cb / (1 - rate)
                        rows_traj.append(dict(case=case, sine=sine, n=n, h=h, ell=ell, Cbar=Cb, rate=rate,
                                              max_ratio=float(np.max(jtraj / (factor * demo))),
                                              median_ratio=float(np.median(jtraj / (factor * demo))),
                                              median_J_traj=float(np.median(jtraj)),
                                              median_J_demo=float(np.median(demo))))
                        # 3. sensor noise: realised reconstruction error as an exogenous input
                        for sigma in (1e-6, 1e-4, 1e-2):
                            rng = np.random.default_rng(seed + n)
                            r = noisy_reconstruction(A, eps, m, obs, h, start, sigma, rng, Cb, rate, rho, L)
                            rows_noise.append(dict(case=case, sine=sine, n=n, h=h, sigma=sigma, **r))
            print(f"hard_example {case} done", flush=True)
    write("hard_example_worst_case.csv", rows_wc)
    write("trajectory_corollary.csv", rows_traj)
    write("reconstruction_noise.csv", rows_noise)
    return rows_wc, rows_traj, rows_noise


def noisy_reconstruction(A, eps, m, obs, h, start, sigma, rng, Cb, rate, rho, L, steps=200):
    """Exact-reconstruction loop vs learner loop with noisy readings (same start, zeta = 0).
    Bound (Theorem 'bounded or vanishing errors'): |dx_t| <= Cb sum_i rate^(t-1-i) C L rho^(h-1) eps_i."""
    from stress_test import chunk_gap as cg
    states, cmds = start
    xs = [states[:, -1].copy(), states[:, -1].copy()]
    ys = [states[:, :, -1].copy(), states[:, :, -1].copy()]
    us = [cmds.copy(), cmds.copy()]
    inv, powers = obs
    n = len(A)
    ratios, epsilons = [], []
    forcing = np.zeros((len(xs[0]), steps))
    noisy = ys[1] + sigma * rng.normal(size=ys[1].shape)      # each reading gets one noise draw
    for t in range(steps):
        cmd0 = cg.predict_from_history(ys[0], us[0], h, 1, obs, cg.fit_tuple(m))[:, 0]
        cmd1 = cg.predict_from_history(noisy, us[1], h, 1, obs, cg.fit_tuple(m))[:, 0]
        # realised reconstruction error on the learner's own context
        first = ys[1].shape[1] - h
        def recon(y):
            r = y[:, first:first + n].copy()
            for i in range(1, n):
                for j in range(i):
                    r[:, i] -= us[1][:, first + j] @ powers[i - j - 1].ravel()
            return r @ inv.T
        e = np.linalg.norm(recon(noisy) - recon(ys[1]), axis=1)
        epsilons.append(float(np.max(e)))
        forcing[:, t] = 1. * L * rho ** (h - 1) * e
        for i, cmd in enumerate((cmd0, cmd1)):
            xs[i] = cg.plant(xs[i], cmd, A, eps)
            ys[i] = np.column_stack((ys[i], xs[i][:, -1]))
            us[i] = np.concatenate((us[i], cmd[:, None]), axis=1)
        noisy = np.column_stack((noisy, xs[1][:, -1] + sigma * rng.normal(size=len(xs[1]))))
        err = np.linalg.norm(xs[1] - xs[0], axis=1)
        bound = Cb * (forcing[:, :t + 1] @ rate ** np.arange(t, -1, -1))
        ratios.append(float(np.max(np.where(bound > 0, err / np.maximum(bound, 1e-300), 0))))
    return dict(max_ratio=max(ratios), max_reconstruction_error=max(epsilons),
                observability_inverse_norm=float(np.linalg.norm(inv, 2)))


def main():
    t0 = time.time()
    summary = {}
    a = audit()
    summary["audit_claims"] = len(a)
    summary["audit_failures"] = [r["claim"] for r in a if not r["holds"]]
    print("audit", time.time() - t0, flush=True)
    rows, skipped = main_bounds()
    summary["main_settings"] = len(rows)
    print("main", time.time() - t0, flush=True)
    summary["nonaligned_settings"] = len(nonaligned())
    print("nonaligned", time.time() - t0, flush=True)
    summary["model_settings"] = len(model_bounds())
    print("model", time.time() - t0, flush=True)
    summary["nonlinear_settings"] = len(nonlinear())
    print("nonlinear", time.time() - t0, flush=True)
    summary["conservatism_systems"] = len(conservatism())
    print("conservatism", time.time() - t0, flush=True)
    hard_example()
    summary["seconds"] = time.time() - t0
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
