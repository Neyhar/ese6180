# State-dimension sweep

From the repository root, run:

```sh
python3 -B observability2/dimensions/run.py
```

This uses NumPy and Matplotlib and reuses the two-state certificate implementation.
The matched cyclic plants have 2, 4, 8, 16 and 32 states. The sensor measures
every coordinate except the actuated coordinate, so two observations suffice
to reconstruct the older state throughout. The simulator, policy gain, pulse,
and decay rate are held fixed. See the L4DC write-up under
`final-report/dimensions/` for the equations, return-matrix derivation and results.

`results/` contains the experiment settings, stability thresholds,
per-setting summaries, individual episode measurements, time-resolved bounds,
and figures in PDF and PNG. A row above the unit periodic gain is an exact
linear instability classification and an equilibrium instability classification
for the nonlinear system. The pulse MSE is a finite-horizon incremental
response. Imitation errors are measured on the unperturbed rollouts.

The original two-state runner remains at `observability2/run.py`.
