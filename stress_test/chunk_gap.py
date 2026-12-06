"""Context versus action chunking on hard-example variants, for both learners.

Two expert closed loops share the plant pair of the scaled Pitfalls hard example:
  deadbeat     F = diag(0, ..., 0, .75)   (the existing study)
  alternating  F = -0.9 I                 (sign-alternating expert, new)
The plant pair, sensor (y = x_n), training data recipe and test starts follow
final simulations/hard_example.py.  Training is run with the midterm probe (sd .05)
and noiselessly (no probe).

For each learner and setting we record:
  * the exact per-action spectral radius of the closed loop at the origin,
  * expert-tracking MSE from 40 matched test starts (200 actions) and the zero-action MSE,
  * for the fitted planner, the theorem's Lambda_{1/2}(h, l) and the pulse/envelope ratio.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pitfalls.coupled.experiment import Settings, test_states
from pitfalls.coupled.system import higher_dimensional_pair
from stress_test import certificates as cert
from stress_test import linear_loops as ll

HE = runpy.run_path(str(ROOT / "final simulations" / "hard_example.py"))
plant, expert, fit_direct, local_direct_rate = (HE[k] for k in ("plant", "expert", "fit_direct", "local_direct_rate"))
reconstruct_map, predict_from_history = HE["reconstruct_map"], HE["predict_from_history"]

S = Settings()
OUT = ROOT / "stress_test" / "results" / "chunk_gap"
EXECUTIONS = (1, 2, 3, 4, 8, 16)
EXPERTS = {"deadbeat": None, "alternating": -.9}
CASES = {f"{e}_{'sine' if sine else 'linear'}_{scale}": (e, sine, scale)
         for e in EXPERTS for sine in (False, True) for scale in (.59, .62, 1.0)}
PROBES = {"probe": .05, "noiseless": 0.}
WARMUP = 79
PULSE = .02


def system(n, expert_name, sine, scale):
    A1, A2, *_ = higher_dimensional_pair(n)
    f = EXPERTS[expert_name]
    if f is None:
        F = np.zeros((n, n))
        F[-1, -1] = .75
    else:
        F = f * np.eye(n)
    A, other = scale * A1, scale * A2
    K, other_K = F - A, F - other
    eps = .01 if sine else 0.
    np.testing.assert_allclose((K - other_K)[:, -1], 0)   # experts agree on the visible line
    cross = max(max(abs(np.linalg.eigvals(A + other_K))), max(abs(np.linalg.eigvals(other + K))))
    return A, K, eps, A1, F, cross


def train(n, A, K, eps, basis, F, seed, probe, last_history):
    """hard_example.train with a configurable probe and no assertion on the fit."""
    rng = np.random.default_rng(seed + 100000)
    x = np.zeros((S.trajectories, n))
    x[:, -1] = np.random.default_rng(seed).uniform(-1, 1, len(x))
    states, inputs, labels = [x], [], []
    for _ in range(S.training_steps):
        target = expert(x, K, eps)
        u = target + probe * rng.normal(size=x.shape)
        x = plant(x, u, A, eps)
        states.append(x)
        inputs.append(u)
        labels.append(target)
    xp = np.stack(states[:-1], axis=1)
    u = np.stack(inputs, axis=1)
    y = np.stack(states[1:], axis=1) - u
    g = xp.reshape(-1, n)
    sin = np.zeros_like(g)
    sin[:, 0] = np.sin(g[:, 0])
    feature = g @ basis.T
    design = np.column_stack((feature.ravel(), sin.ravel())) if eps else feature.ravel()[:, None]
    coeff = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    fitted_A = coeff[0] * basis
    fitted_sine = coeff[1] if eps else 0.
    z = np.column_stack((g, sin[:, 0])) if eps else g
    gram = z.T @ z
    gram.flat[::len(gram) + 1] += S.ridge
    coeff = solve(gram, z.T @ np.stack(labels, axis=1).reshape(-1, n), assume_a="pos")
    fitted_K = coeff[:n].T
    fitted_sine_policy = coeff[-1] if eps else np.zeros(n)
    closed_A = fitted_A + fitted_K
    residual = fitted_sine_policy.copy()
    residual[0] += fitted_sine
    rho = max(np.linalg.norm(A, 2) + eps, np.linalg.norm(closed_A, 2) + np.linalg.norm(residual))
    L = np.linalg.norm(fitted_K, 2) + np.linalg.norm(fitted_sine_policy)
    times = np.arange(last_history - 1, S.training_steps - S.horizon + 1)
    clean = xp[:, times].reshape(-1, n)
    targets = []
    for _ in range(S.horizon):
        targets.append(expert(clean, K, eps))
        clean = clean @ F.T
    model = dict(fitted_A=fitted_A, fitted_sine=fitted_sine, K=fitted_K, sine=fitted_sine_policy,
                 closed=closed_A, residual=residual, rho=rho, L=L)
    # General (C, rho) constants for the linear cases: spectral radius + .01 margin.
    rho_gen = max(max(abs(np.linalg.eigvals(A))), max(abs(np.linalg.eigvals(closed_A)))) + .01
    model["rho_gen"], model["C_gen"] = rho_gen, None
    if not eps and rho_gen < 1:
        model["C_gen"] = max(cert.transient_constants(A, rho_gen), cert.transient_constants(closed_A, rho_gen))
    return xp, u, times, np.concatenate(targets, axis=1), model


def histories(F, K, A, eps, pulse=False):
    """Expert-filled history ending at the 40 midterm test states (hidden part injected
    through the last applied input, as in hard_example.initial_history)."""
    n = len(A)
    _, test = test_states(n, S.test_pairs, S.test_seed)
    test = test[1::3]
    x = np.zeros((1 if pulse else len(test), n))
    f = F[-1, -1]
    if not pulse:
        x[:, -1] = test[:, -1] * f ** (-WARMUP)
    states, cmds = [x], []
    for t in range(WARMUP):
        u = expert(x, K, eps)
        if t == WARMUP - 1 and not pulse:
            u += np.column_stack((test[:, :-1], np.zeros(len(test))))
        x = plant(x, u, A, eps)
        states.append(x)
        cmds.append(u)
    if not pulse:
        np.testing.assert_allclose(x, test, atol=1e-8)
    return np.stack(states, axis=1), np.stack(cmds, axis=1)


def fit_tuple(m):
    return (m["K"], m["sine"], m["closed"], m["residual"], m["rho"], m["L"])


def deploy(A, K, eps, history, h, ell, *, weights=None, model=None, observer=None, baseline=None,
           pulse=False, steps=None):
    states, initial_commands = history
    x = states[:, -1].copy()
    y = states[:, :, -1].copy()
    u = initial_commands.copy()
    out = []
    plan = None
    for t in range(steps or S.steps):
        if baseline == "expert":
            cmd = expert(x, K, eps)
        elif baseline == "zero":
            cmd = np.zeros_like(x)
        else:
            k = t % ell
            if k == 0:
                if weights is not None:
                    past = u[:, -h + 1:].reshape(len(x), -1) if h > 1 else u[:, :0].reshape(len(x), 0)
                    feats = np.column_stack((y[:, -h:], past))
                    plan = (feats @ weights[:, :ell * len(A)]).reshape(len(x), ell, len(A))
                else:
                    plan = predict_from_history(y, u, h, ell, observer, fit_tuple(model))
            cmd = plan[:, k].copy()
        if pulse and t == 0:
            cmd[:, 0] += PULSE
        with np.errstate(over="ignore", invalid="ignore"):
            x = plant(x, cmd, A, eps)
        out.append(x)
        y = np.column_stack((y, x[:, -1]))
        u = np.concatenate((u, cmd[:, None]), axis=1)
    return np.stack(out, axis=1)


def planner_rate(A, eps, m, h, ell):
    """Exact local rate of the fitted planner loop (Jacobians at the origin)."""
    n = len(A)
    Aj = A.copy()
    Aj[0, 0] += eps
    Kj = m["K"].copy()
    Kj[:, 0] += m["sine"]
    Fj = m["closed"].copy()
    Fj[:, 0] += m["residual"]
    return ll.spectral_rate(Aj, np.eye(n), Kj, Fj, h, ell)


def mse(traj, ref):
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.sum((traj - ref) ** 2, axis=2)
    return float(np.mean(np.where(np.isfinite(e), e, np.inf)))


def run(dimensions=S.dimensions, seeds=S.seeds):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, oracle = [], []
    for case, (ename, sine, scale) in CASES.items():
        for n in dimensions:
            A, K, eps, basis, F, cross = system(n, ename, sine, scale)
            obs = reconstruct_map(A)
            start = histories(F, K, A, eps)
            zero_start = histories(F, K, A, eps, pulse=True)
            ref = deploy(A, K, eps, start, 1, 1, baseline="expert")
            zero = mse(deploy(A, K, eps, start, 1, 1, baseline="zero"), ref)
            Aj = A.copy(); Aj[0, 0] += eps
            # Oracle SRF: exact model, exact expert, exact reconstruction (no learning).
            for h in range(1, 3 * n + 25):
                for ell in EXECUTIONS:
                    oracle.append(dict(case=case, expert=ename, sine=sine, scale=scale, n=n, h=h, ell=ell,
                                       rate=ll.spectral_rate(Aj, np.eye(n), K, F, h, ell),
                                       cross_rate=cross))
            direct_h = sorted(set(range(1, n + 3)) | {2 * n, 3 * n, 24, 32, 40} - {0})
            planner_h = sorted(set(range(n, n + 13)) | {2 * n, 3 * n, 24, 32, 40, 48, 64})
            for probe_name, probe in PROBES.items():
                for seed in seeds:
                    data, applied, times, targets, m = train(n, A, K, eps, basis, F, seed, probe, 65)
                    base = dict(case=case, expert=ename, sine=sine, scale=scale, n=n, probe=probe_name,
                                seed=seed, zero_mse=zero, rho=m["rho"], L=m["L"],
                                assumptions=bool(m["rho"] < 1), rho_gen=m["rho_gen"],
                                C_gen="" if m["C_gen"] is None else m["C_gen"])
                    for h in direct_h:
                        w = fit_direct(data, applied, times, targets, h)
                        for ell in EXECUTIONS:
                            loss = mse(deploy(A, K, eps, start, h, ell, weights=w), ref)
                            rows.append(dict(base, learner="direct", h=h, ell=ell, tracking_mse=loss,
                                             rate=local_direct_rate(A, eps, w, h, ell),
                                             lambda_half="", pulse_ratio="", lambda_gen="", pulse_ratio_gen=""))
                    for h in planner_h:
                        for ell in EXECUTIONS:
                            loss = mse(deploy(A, K, eps, start, h, ell, model=m, observer=obs), ref)
                            lam, bound = ("", None)
                            ratio = ""
                            resp = None
                            if m["rho"] < 1:
                                lam, bound, lr = cert.transient(h, ell, 1., m["L"], m["rho"])
                                if bound is not None:
                                    resp = deploy(A, K, eps, zero_start, h, ell, model=m, observer=obs,
                                                  pulse=True)
                                    env = PULSE * bound * lr ** np.arange(S.steps)
                                    ratio = float(np.max(np.linalg.norm(resp[0], axis=1) / env))
                            lam_g, ratio_g = "", ""
                            if m["C_gen"] is not None:
                                lam_g, bound_g, lr_g = cert.transient(h, ell, m["C_gen"], m["L"], m["rho_gen"])
                                if bound_g is not None:
                                    if resp is None:
                                        resp = deploy(A, K, eps, zero_start, h, ell, model=m, observer=obs,
                                                      pulse=True)
                                    env = PULSE * bound_g * lr_g ** np.arange(S.steps)
                                    ratio_g = float(np.max(np.linalg.norm(resp[0], axis=1) / env))
                            rows.append(dict(base, learner="planner", h=h, ell=ell, tracking_mse=loss,
                                             rate=planner_rate(A, eps, m, h, ell),
                                             lambda_half=lam, pulse_ratio=ratio,
                                             lambda_gen=lam_g, pulse_ratio_gen=ratio_g))
            print(f"chunk_gap: {case} n={n} done", flush=True)
            write("metrics.csv", rows)
            write("oracle_rates.csv", oracle)
    config = dict(cases={k: list(v) for k, v in CASES.items()}, experts=EXPERTS, dimensions=list(dimensions),
                  seeds=list(seeds), probes=PROBES, executions=EXECUTIONS, warmup=WARMUP, pulse=PULSE,
                  test_starts=S.test_pairs, scored_actions=S.steps, trajectories=S.trajectories,
                  training_actions=S.training_steps, prediction_horizon=S.horizon, ridge=S.ridge, alpha=.5)
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return rows, oracle


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if "--pilot" in sys.argv:
        run(dimensions=(2, 4), seeds=(1118,))
    else:
        run()
