"""Test repeated state reconstruction with a fixed scalar sensor."""
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from .run import DIMENSIONS, H_MAX, certificate, plant, stability_grid, write


def reconstruct_scalar(readings, coupling, half):
    """Recover the state at the first reading from consecutive noiseless y=x_1."""
    differences = list(readings)
    state = []
    while differences:
        state.append(differences[0])
        differences = [
            (right - half * left) / coupling
            for left, right in zip(differences, differences[1:])
        ]
    return state


def audit(n, rng):
    # Decimal arithmetic separates conditioning from the reconstruction identity.
    half = Decimal("0.5")
    coupling = Decimal("0.1").sqrt()
    rms_error = []
    decimal_error = Decimal(0)
    for _ in range(40):
        initial = rng.normal(size=n)
        inputs = rng.normal(size=n - 1)
        precise = list(map(Decimal, initial.tolist()))
        x = initial.copy()
        double_readings, precise_readings = [x[0]], [precise[0]]
        for u in inputs:
            x = plant(x, u, nonlinear=False)
            double_readings.append(x[0])
            precise = [
                half * left + coupling * right
                for left, right in zip(precise, precise[1:] + precise[:1])
            ]
            precise[-1] += Decimal(float(u))
            precise_readings.append(precise[0])
        recovered = reconstruct_scalar(precise_readings, coupling, half)
        decimal_error = max(decimal_error, max(
            abs(a - Decimal(float(b))) for a, b in zip(recovered, initial)
        ))
        double = reconstruct_scalar(double_readings, np.sqrt(.1), .5)
        rms_error.append(np.linalg.norm(double - initial))
    assert decimal_error < Decimal("1e-40")
    return max(rms_error)


def main():
    rng = np.random.default_rng(618)
    output = Path(__file__).parent / "results"
    output.mkdir(exist_ok=True)
    rows = []
    with localcontext() as ctx:
        ctx.prec = 70
        for n in DIMENSIONS:
            margins = stability_grid(n)
            one_action = next(h for h in range(n, H_MAX + 1) if margins[h, 1] < 1)
            certified = next(h for h in range(n, H_MAX + 1) if certificate(h, 1)[0] < 1)
            rows.append(dict(
                n=n, readings_required=n, difference_rounds=n-1,
                pairwise_updates=n*(n-1)//2, stable_one_action_history=one_action,
                certified_one_action_history=certified,
                max_float64_state_error=audit(n, rng),
                last_reading_noise_gain=np.sqrt(.1)**(1-n),
            ))
    write(output / "scalar_sensor.csv", rows)


if __name__ == "__main__":
    main()
