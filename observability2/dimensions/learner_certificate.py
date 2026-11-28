"""Direct certificate check for a fitted policy that uses the theorem's architecture."""
from pathlib import Path

import mpmath as mp
import numpy as np

from .learner import SETTINGS, collect
from .run import DIMENSIONS, H_MAX, RATE, certificate, write
from .sensor_comparison import rollout


def main():
    rows = []
    with mp.workdps(60):
        half, coupling, pulse = mp.mpf(".5"), mp.sqrt(mp.mpf(".1")), mp.mpf(".02")
        for n in DIMENSIONS:
            for nonlinear in (False, True):
                states, _, times, targets = collect(n, nonlinear, 1118, "recovery", SETTINGS)
                x = states[:, times, -1].ravel()
                # Restricted ridge fit on the privileged hidden training coordinate.
                gain = float((x @ targets[:, 0]) / (x @ x + SETTINGS.ridge))
                assert -.5 <= gain <= 0  # 0 <= .5 + gain <= .5 in the simulator
                for sensor, h in (("wide", 16), ("scalar", max(16, n))):
                    coefficient, constant = certificate(h, 1, policy_gain=abs(gain))
                    assert coefficient < 1
                    history = [[mp.mpf(0)] * n] * H_MAX
                    error = rollout(history, h, 1, sensor, nonlinear, pulse, half, coupling,
                                    gain=mp.mpf(gain), matched_model=True)
                    bound = constant * float(pulse) * RATE ** np.arange(len(error))
                    ratio = max(error / bound)
                    assert ratio <= 1 + 1e-10
                    rows.append(dict(n=n, nonlinear=nonlinear, sensor=sensor, history=h,
                                     fitted_gain=gain, certificate_gain=coefficient,
                                     bound_factor=constant, max_ratio=ratio))
    output = Path(__file__).parent / "results" / "pitfalls_learner"
    write(output / "certificate_check.csv", rows)
    print(f"{len(rows)} certified fitted-policy pairs; max ratio {max(r['max_ratio'] for r in rows):.4f}")


if __name__ == "__main__":
    main()
