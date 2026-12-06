"""Run matched pulse experiments around stability and certificate thresholds."""
from pathlib import Path

import numpy as np

from .run import (
    DIMENSIONS, ELL_MAX, H_MAX, RATE, STEPS, certificate, expert_data,
    plt, rollout, save, stability_grid, write,
)

PULSES = (.002, .02, .2)
FIGURES = Path(__file__).resolve().parents[2] / "final-report" / "pulse-study"


def experiment():
    rows, profiles, thresholds = [], {}, []
    for n in DIMENSIONS:
        margins = stability_grid(n)
        h_stable = next(h for h in range(2, H_MAX + 1) if margins[h, 1] < 1)
        ell_stable = next(ell for ell in range(1, ELL_MAX + 1) if margins[2, ell] < 1)
        thresholds.append(dict(n=n, first_stable_history=h_stable, first_stable_chunk=ell_stable))
        settings = {
            (2, 1), (h_stable - 1, 1), (h_stable, 1), (33, 1), (34, 1),
            (2, ell_stable - 1), (2, ell_stable), (2, 48), (2, 49), (34, 33),
        }
        if n == 2:
            settings.add((8, 1))
        for nonlinear in (False, True):
            warm = expert_data(n, nonlinear)
            for start, initial in (("equilibrium", np.zeros_like(warm[:, :1])), ("warm-up", warm)):
                for h, ell in sorted(settings):
                    gain, constant = certificate(h, ell)
                    for pulse in PULSES:
                        error, _, _ = rollout(initial, h, ell, nonlinear, pulse=pulse)
                        np.testing.assert_allclose(error[0], pulse, rtol=0, atol=1e-12)
                        assert np.isfinite(error).all()
                        envelope = error.max(axis=1) / pulse
                        ratios = envelope / (constant * RATE ** np.arange(STEPS))
                        if gain < 1:
                            np.testing.assert_array_less(ratios, 1 + 1e-10)
                        key = n, nonlinear, start, h, ell, pulse
                        profiles[key] = envelope
                        rows.append(dict(
                            n=n, nonlinear=nonlinear, start=start, h=h, ell=ell, pulse=pulse,
                            pairs=error.shape[1], periodic_gain=margins[h, ell], certificate_gain=gain,
                            peak_over_pulse=envelope.max(), step20_over_pulse=envelope[19],
                            step200_over_pulse=envelope[-1], bound_factor_at_step1=constant,
                            ratio_at_step10=ratios[9], max_ratio=ratios.max(),
                        ))
    return rows, profiles, thresholds


def figures(profiles, thresholds):
    steps = np.arange(1, STEPS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for n, ax in zip((2, 8), axes):
        row = next(row for row in thresholds if row["n"] == n)
        h = row["first_stable_history"]
        for history, label in ((h-1, "Just below stability"), (h, "First stable"), (34, "Certified")):
            envelope = profiles[n, False, "equilibrium", history, 1, .02]
            ax.semilogy(steps, envelope, label=f"{label} (h={history})")
        ax.set(title=f"{n} states, one action per plan", xlabel="Steps after pulse",
               ylabel="State error / pulse size")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    save(fig, FIGURES, "history")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for ax, (h, ell) in zip(axes, ((34, 1), (34, 33))):
        _, constant = certificate(h, ell)
        factor = constant * RATE ** (steps - 1)
        for start in ("equilibrium", "warm-up"):
            curve = profiles[2, True, start, h, ell, .02]
            ax.semilogy(steps[:40], (curve / factor)[:40], label=start.capitalize())
        ax.axhline(1, color="#555555", ls="--", label="Error equals bound")
        ax.set(title=f"History {h}, chunk {ell}", xlabel="Steps after pulse",
               ylabel="Measured error / bound")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    save(fig, FIGURES, "tightness")

    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for nonlinear, style in ((False, "--"), (True, "-")):
        for pulse, color in zip(PULSES, ("#2878b5", "#268a64", "#a44343")):
            curve = profiles[2, nonlinear, "equilibrium", 8, 1, pulse]
            ax.semilogy(steps, curve, style, color=color,
                        label=f"{'Sine' if nonlinear else 'Linear'}, pulse {pulse:g}")
    ax.set(xlabel="Steps after pulse", ylabel="State error / pulse size",
           title="Pulse size matters away from the nonlinear equilibrium")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=.2)
    save(fig, FIGURES, "pulse_size")


def main():
    rows, profiles, thresholds = experiment()
    output = Path(__file__).parent / "results"
    output.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write(output / "pulse_study.csv", rows)
    write(output / "pulse_study_thresholds.csv", thresholds)
    figures(profiles, thresholds)
    certified = [row for row in rows if row["certificate_gain"] < 1]
    print(f"{len(rows)} settings, {sum(row['pairs'] for row in rows)} pairs")
    print(f"{sum(row['pairs'] for row in certified)} certified pairs; "
          f"largest measured-to-bound ratio: {max(row['max_ratio'] for row in certified):.4f}")


if __name__ == "__main__":
    main()
