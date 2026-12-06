"""Train once, then compare history and chunk length for a fixed controller."""
import csv
import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observability2.dimensions.learner import SETTINGS
from observability2.dimensions.run import DIMENSIONS, plant, plt, save
from observability2.dimensions.scalar_sensor import reconstruct_scalar
from observability2.dimensions.sensor_comparison import transition

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
EXPERT = -1.2
MODEL_POLE = -.8
HM, EM, STEPS = 48, 100, 200


def fit(n, nonlinear, seed):
    """Fit the current expert command, using privileged states only in training."""
    start = np.random.default_rng(seed)
    noise = np.random.default_rng(seed + 100000)
    x = np.zeros((SETTINGS.trajectories, n))
    x[:, 0] = start.uniform(-1, 1, len(x))
    energy = cross = 0.
    for _ in range(SETTINGS.training_steps):
        hidden = x[:, -1]
        label = EXPERT * hidden
        energy += hidden @ hidden
        cross += hidden @ label
        x = plant(x, label + SETTINGS.probe_scale * noise.normal(size=len(x)), nonlinear)
    return cross / (energy + SETTINGS.ridge)


def rate_grid(n, gain, pole):
    """Linear boundary map on the current state and last h-1 hidden coordinates."""
    a = np.sqrt(.1)
    A = .5*np.eye(n) + a*np.roll(np.eye(n), -1, axis=0)
    rates = {}
    for h in range(2, HM+1):
        dim = n+h-1
        origin = np.eye(dim)
        history, current = origin[:h-1], origin[h-1:]
        oldest = origin[0]
        response = gain*pole**(h-1)
        for ell in range(1, EM+1):
            next_state = A @ current
            next_state[-1] += response*oldest
            history = np.concatenate((history[1:], current[-1:]))
            current = next_state
            response *= pole
            boundary = np.concatenate((history, current))
            rates[h, ell] = max(abs(np.linalg.eigvals(boundary)))**(1/ell)
    return rates


def certificate(h, ell, gain, rho):
    q = np.sqrt(rho)
    p, r = divmod(h-1, ell)
    tail = ell*q**ell/(1-q**ell)
    delay_gain = abs(gain)/rho*q**((p+1)*ell)*(ell-r+tail)
    if delay_gain >= 1:
        return delay_gain, None
    sigma = q**(h-1)*max(q**k*(k+tail) for k in range(ell))
    return delay_gain, 1+abs(gain)*sigma/(rho*(1-delay_gain))


def simulate(n, nonlinear, sensor, h, ell, gain, pole, start="zero", controller="fitted"):
    """Use sensor histories at deployment; compare nominal and pulsed copies."""
    with mp.workdps(65):
        half, a = mp.mpf(".5"), mp.sqrt(mp.mpf(".1"))
        gain, pole = mp.mpf(gain), mp.mpf(pole)
        pulse = mp.mpf(".02")
        visible = n-1 if sensor == "expanding" else 1
        x = [mp.mpf(0)]*n
        if start == "warm":
            x[0] = mp.mpf(".8")
            x[-1] = mp.mpf(".3")
        warm = [x[:visible]]
        for _ in range(HM-1):
            x = transition(x, mp.mpf(str(EXPERT))*x[-1], nonlinear, half, a)
            warm.append(x[:visible])
        states, histories = [x, x], [warm.copy(), warm.copy()]
        result, tracking = [], []
        plan = [None, None]
        expert = x
        for t in range(STEPS):
            for i in range(2):
                state = states[i]
                if controller == "fitted":
                    if t % ell == 0:
                        readings = histories[i][-h:]
                        if sensor == "expanding":
                            hidden = (readings[1][-1]-half*readings[0][-1])/a
                        else:
                            hidden = reconstruct_scalar([y[0] for y in readings[:n]], a, half)[-1]
                        plan[i] = gain*pole**(h-1)*hidden
                    action = plan[i]
                    plan[i] *= pole
                else:
                    action = mp.mpf(str(EXPERT))*state[-1] if controller == "expert" else 0
                states[i] = transition(state, action+(pulse if t == 0 and i == 1 else 0),
                                       nonlinear, half, a)
                histories[i].append(states[i][:visible])
            expert = transition(expert, mp.mpf(str(EXPERT))*expert[-1]+(pulse if t == 0 else 0),
                                nonlinear, half, a)
            result.append(float(mp.sqrt(mp.fsum((a-b)**2 for a,b in zip(*states)))))
            tracking.append(float(mp.fsum((a-b)**2 for a,b in zip(states[1], expert))))
        return np.array(result), float(np.mean(tracking))


def first(predicate, values):
    return next((value for value in values if predicate(value)), None)


def write(name, rows):
    with (RESULTS/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(pilot=False):
    RESULTS.mkdir(exist_ok=True)
    dims = (2,) if pilot else DIMENSIONS
    thresholds, pulses, cases, fits = [], [], [], []
    for n in dims:
        for nonlinear in (False, True):
            for seed in SETTINGS.seeds:
                gain = fit(n, nonlinear, seed)
                pole = MODEL_POLE + gain - EXPERT
                rho = max(abs(pole), abs(MODEL_POLE), .5+np.sqrt(.1))
                assert rho < 1
                rates = rate_grid(n, gain, pole)
                fits.append(dict(n=n, nonlinear=nonlinear, seed=seed, gain=gain, pole=pole, rho=rho))
                for sensor, minimum in (("expanding", 2), ("scalar", n)):
                    for h in range(2, HM+1):
                        stable = certified = None
                        if h >= minimum:
                            stable = first(lambda e: rates[h,e] < 1, range(1, EM+1))
                            certified = first(lambda e: certificate(h,e,gain,rho)[0] < 1, range(1, EM+1))
                        thresholds.append(dict(n=n, nonlinear=nonlinear, seed=seed, sensor=sensor,
                                               h=h, available=h>=minimum, stable=stable, certified=certified,
                                               one_action_rate=rates[h,1] if h>=minimum else None))
                    if seed != SETTINGS.seeds[0]:
                        continue
                    h = first(lambda h: rates[h,1]>=1 and any(rates[h,e]<1 for e in range(2,EM+1)),
                              range(minimum, HM+1))
                    certified_h = first(lambda k: certificate(k,1,gain,rho)[0]<1,
                                        range(minimum, HM+1))
                    assert certified_h is not None
                    if h is None:
                        print(f"No feasible transition at n={n}, {sensor}, sine={nonlinear}", flush=True)
                        h = minimum
                        settings = [("first_feasible_one",h,1)]
                    else:
                        ell = first(lambda e: rates[h,e]<1, range(2, EM+1))
                        last_unstable = max(k for k in range(minimum, HM+1) if rates[k,1]>=1)
                        long_h = last_unstable+1
                        assert long_h <= HM
                        settings = [("short_one",h,1),("short_chunk",h,ell),("long_one",long_h,1)]
                    settings.extend((("certified_one",certified_h,1),("expert",h,1),("zero",h,1)))
                    for label, hh, ee in settings:
                        controller = label if label in ("expert","zero") else "fitted"
                        error, tracking = simulate(n,nonlinear,sensor,hh,ee,gain,pole,controller=controller)
                        _, warm_tracking = simulate(n,nonlinear,sensor,hh,ee,gain,pole,"warm",controller)
                        lam, C = certificate(hh,ee,gain,rho) if controller=="fitted" else (None,None)
                        bound = C*.02*np.sqrt(rho)**np.arange(STEPS) if C else [None]*STEPS
                        ratio = max(error/bound) if C else None
                        if C: assert ratio <= 1+1e-10
                        key = dict(n=n, nonlinear=nonlinear, seed=seed, sensor=sensor, case=label,h=hh,ell=ee)
                        cases.append(dict(**key, rate=rates[hh,ee] if controller=="fitted" else None,
                                          certificate_gain=lam, peak=max(error), end=error[-1],
                                          tracking_mse=tracking,warm_tracking_mse=warm_tracking,bound_ratio=ratio))
                        pulses.extend(dict(**key,step=t,error=x,bound=b)
                                      for t,(x,b) in enumerate(zip(error,bound),1))
                    if n==2:
                        lookup={r["case"]:r for r in cases if r["n"]==n and r["nonlinear"]==nonlinear and r["sensor"]==sensor}
                        assert lookup["short_one"]["end"] > .02
                        assert lookup["short_chunk"]["end"] < .02
                        assert lookup["long_one"]["end"] < .02
        print(f"Completed n={n}", flush=True)
    prefix = "pilot_" if pilot else ""
    for name, rows in (("fits",fits),("thresholds",thresholds),("cases",cases),("pulses",pulses)):
        write(prefix+name+".csv",rows)
    if not pilot:
        config = dict(dimensions=DIMENSIONS, seeds=SETTINGS.seeds, expert_gain=EXPERT,
                      simulator_nominal_pole=MODEL_POLE, probe_sd=SETTINGS.probe_scale,
                      training_trajectories=SETTINGS.trajectories, training_steps=SETTINGS.training_steps,
                      ridge=SETTINGS.ridge, history_max=HM, chunk_max=EM, scored_steps=STEPS,
                      pulse=.02, pulse_seed=SETTINGS.seeds[0], alpha=.5, arithmetic_digits=65)
        (RESULTS/"config.json").write_text(json.dumps(config, indent=2)+"\n")
        figures(thresholds,pulses)


def figures(thresholds,pulses):
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,sensor in zip(axes,("expanding","scalar")):
        for n in DIMENSIONS:
            rows=[r for r in thresholds if r["n"]==n and not r["nonlinear"] and
                  r["sensor"]==sensor and r["seed"]==SETTINGS.seeds[0]]
            line,=ax.plot([r["h"] for r in rows],[r["stable"] for r in rows], label=f"{n} states")
            ax.plot([r["h"] for r in rows],[r["certified"] for r in rows],"--",color=line.get_color())
        ax.set(title=f"{sensor.capitalize()} sensor",xlabel="Readings in history",ylabel="Shortest chunk")
        ax.set_yscale("log", base=2)
        ax.set_yticks([1, 2, 4, 8, 16, 32, 64], labels=["1", "2", "4", "8", "16", "32", "64"])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Stable chunk (solid) and theorem-certified chunk (dashed)")
    save(fig,RESULTS,"thresholds")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for case,label in (("short_one","Short history, one action"),("short_chunk","Short history, longer chunk"),
                       ("long_one","Longer history, one action"),("certified_one","Certified history, one action")):
        rows=[r for r in pulses if r["n"]==2 and not r["nonlinear"] and
              r["sensor"]=="expanding" and r["case"]==case]
        line,=ax.semilogy([r["step"] for r in rows],[r["error"] for r in rows],
                         label=f"{label} ({rows[0]['h']}, {rows[0]['ell']})")
        if rows[0]["bound"] is not None:
            ax.semilogy([r["step"] for r in rows],[r["bound"] for r in rows],"--",
                        color=line.get_color(),label="Theorem bound")
    ax.set(xlabel="Steps after pulse",ylabel="State difference (Euclidean norm)")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    save(fig,RESULTS,"transition")


if __name__=="__main__":
    main(pilot="--pilot" in sys.argv)
