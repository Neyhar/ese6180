"""Compare a single pulse in three two-state cases from the dimension sweep."""
from pathlib import Path

import numpy as np

from .run import H_MAX, PULSE, RATE, STEPS, certificate, local_rate, plt, rollout, save, write


def main():
    output = Path(__file__).parent / "results"
    output.mkdir(exist_ok=True)
    # Zero is an equilibrium, so the nominal trajectory remains at zero.
    equilibrium = np.zeros((H_MAX + STEPS, 1, 2))
    steps = np.arange(1, STEPS + 1)
    cases = (
        (8, 1, "Unstable", "#a44343"),
        (11, 1, "Stable, uncertified", "#2878b5"),
        (34, 33, "Certified", "#268a64"),
    )
    fig, (response, zoom) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    rows = []
    for h, ell, label, color in cases:
        error, _, _ = rollout(equilibrium, h, ell, nonlinear=False)
        error = error[:, 0]
        gain, constant = certificate(h, ell)
        rate = local_rate(h, ell)
        bound = constant * PULSE * RATE ** (steps - 1)
        response.semilogy(steps, error, color=color, label=f"{label} ({h}, {ell})")
        if gain < 1:
            np.testing.assert_array_less(error, bound + 1e-12)
            response.semilogy(steps, bound, "--", color=color, label="Theorem bound")
            zoom.plot(steps[:15], error[:15], "o-", color=color, label="Measured")
            zoom.plot(steps[:15], bound[:15], "--", color=color, label="Theorem bound")
        print(f"{h=}, {ell=}: gain={gain:.4f}, rate={rate:.4f}, "
              f"error at step 200={error[-1]:.4g}, bound constant={constant:.4g}")
        for step, measured, limit in zip(steps, error, bound):
            rows.append(dict(h=h, ell=ell, step=step, error=measured,
                             bound=limit if gain < 1 else "", certificate_gain=gain,
                             boundary_rate=rate))
    response.set(title="Same pulse, three feedback settings", xlabel="Steps after pulse",
                 ylabel="State error")
    zoom.set(title="Certified case, first 15 steps", xlabel="Steps after pulse",
             ylabel="State error")
    for ax in (response, zoom):
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    save(fig, output, "certificate_example")
    write(output / "certificate_example.csv", rows)


if __name__ == "__main__":
    main()
