"""Deploy both sensors on matched linear and sine plants at 60-digit precision."""
from pathlib import Path

import mpmath as mp
import numpy as np

from .run import DIMENSIONS, H_MAX, certificate, plt, save, stability_grid, write
from .scalar_sensor import reconstruct_scalar

STEPS = 200
FIGURES = Path(__file__).resolve().parents[2] / "final-report" / "dimensions" / "figures"


def transition(x, u, nonlinear, half, coupling):
    wrap = coupling * x[0]
    if nonlinear:
        wrap = mp.mpf(".1") * mp.sin(x[0] / coupling)
    return [half * left + coupling * right for left, right in zip(x, x[1:])] + [
        half * x[-1] + wrap + u
    ]


def observe(x, sensor):
    return x[:1] if sensor == "scalar" else x[:-1]


def rollout(warmup, h, ell, sensor, nonlinear, pulse, half, coupling,
            *, gain=None, matched_model=False):
    n = len(warmup[0])
    minimum = n if sensor == "scalar" else 2
    if h < minimum:
        raise ValueError(f"{sensor} sensor requires at least {minimum} readings")
    states = [warmup[-1], warmup[-1]]
    readings = [[observe(x, sensor) for x in warmup] for _ in states]
    error = []
    gain = mp.mpf("2.4") if gain is None else gain
    for t in range(0, STEPS, ell):
        plans = []
        for history in readings:
            oldest = len(history) - h
            if sensor == "scalar":
                samples = [row[0] for row in history[oldest:oldest+n]]
                simulated = reconstruct_scalar(samples, coupling, half)
            else:
                first, second = history[oldest:oldest+2]
                simulated = first + [(second[-1] - half * first[-1]) / coupling]
            for _ in range(h-1):
                simulated = transition(simulated, gain * simulated[-1] if matched_model else 0,
                                       nonlinear, half, coupling)
            plans.append(simulated)
        for step in range(t, min(t+ell, STEPS)):
            for i in range(2):
                u = gain * plans[i][-1] + (pulse if i == 1 and step == 0 else 0)
                states[i] = transition(states[i], u, nonlinear, half, coupling)
                readings[i].append(observe(states[i], sensor))
                plans[i] = transition(plans[i], gain * plans[i][-1] if matched_model else 0,
                                      nonlinear, half, coupling)
            error.append(float(mp.sqrt(mp.fsum((a-b)**2 for a, b in zip(*states)))))
    return np.array(error)


def experiment():
    rows, curves = [], {}
    rng = np.random.default_rng(618)
    with mp.workdps(60):
        half, coupling, pulse = mp.mpf(".5"), mp.sqrt(mp.mpf(".1")), mp.mpf(".02")
        for n in DIMENSIONS:
            margins = stability_grid(n)
            first = next(h for h in range(2, H_MAX + 1) if margins[h, 1] < 1)
            settings = sorted({(first-1, 1), (first, 1), (max(n, first), 1), (34, 1), (34, 33)})
            for nonlinear in (False, True):
                initial = [mp.mpf(float(x)) for x in rng.normal(size=n)]
                warm = [initial]
                for t in range(H_MAX-1):
                    u = -mp.mpf(".2") * warm[-1][-1] + mp.mpf(".4") * mp.cos(mp.mpf(t)/5)
                    warm.append(transition(warm[-1], u, nonlinear, half, coupling))
                for start, history in (("equilibrium", [[mp.mpf(0)]*n]*H_MAX), ("warm-up", warm)):
                    for h, ell in settings:
                        gain, constant = certificate(h, ell)
                        for sensor in ("wide", "scalar"):
                            feasible = sensor == "wide" or h >= n
                            row = dict(n=n, nonlinear=nonlinear, start=start, h=h, ell=ell,
                                       sensor=sensor, feasible=feasible, certificate_gain=gain,
                                       step200_error="", max_bound_ratio="")
                            if feasible:
                                error = rollout(history, h, ell, sensor, nonlinear, pulse, half, coupling)
                                np.testing.assert_allclose(error[0], float(pulse), rtol=0, atol=1e-14)
                                key = n, nonlinear, start, h, ell
                                if sensor == "wide":
                                    curves[key] = error
                                else:
                                    np.testing.assert_allclose(error, curves[key], rtol=1e-11, atol=1e-30)
                                row["step200_error"] = error[-1]
                                if gain < 1:
                                    rate = float(mp.sqrt(half + coupling))
                                    bound = constant * float(pulse) * rate ** np.arange(STEPS)
                                    row["max_bound_ratio"] = max(error / bound)
                                    assert row["max_bound_ratio"] <= 1 + 1e-10
                            rows.append(row)
            print(f"Finished n={n}", flush=True)
    return rows, curves


def main():
    rows, curves = experiment()
    output = Path(__file__).parent / "results"
    write(output / "sensor_comparison.csv", rows)
    steps = np.arange(1, STEPS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for ax, n in zip(axes, (4, 32)):
        selected = sorted((h, e) for d, nonlinear, start, h, e in curves
                          if d == n and nonlinear and start == "warm-up" and e == 1)
        for h, ell in selected:
            sensors = "both sensors" if h >= n else "expanding sensor only"
            ax.semilogy(steps, curves[n, True, "warm-up", h, ell], label=f"h={h}, {sensors}")
        ax.set(title=f"{n} states, sine plant", xlabel="Steps after pulse", ylabel="State error")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    save(fig, FIGURES, "sensor_comparison")
    completed = [r for r in rows if r["feasible"]]
    certified = [r for r in completed if r["max_bound_ratio"] != ""]
    print(f"{len(completed)} completed pairs; {len(rows)-len(completed)} infeasible settings; "
          f"{len(certified)} certified pairs; max bound ratio {max(r['max_bound_ratio'] for r in certified):.4f}")


if __name__ == "__main__":
    main()
