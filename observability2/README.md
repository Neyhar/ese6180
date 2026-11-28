# History and executed chunk length

Run from the ESE 618 project workspace with Python, NumPy and Matplotlib.

```sh
python3 observability2/run.py
```

The default sweep uses histories from 2 through 36, executed lengths from 1
through 56, and 100 evaluation steps for each of five paired seeds.
`--output`, `--max-history`, `--max-chunk`, and `--steps` customize a run.
The command writes `metrics.csv` and `stability.png` to `observability2/results/`
by default.

## Systems and policies

The nonlinear plant is equation (7.98) of Chapter 7, Example 7.37.
Its update is `x1+ = .5*x1 + x2` and
`x2+ = .5*x2 + .1*sin(x1) + u`. Its linearization replaces the sine with the
identity. The sensor reports only `y = x1`. For the oldest time `s` in the
history, `(y[s], y[s+1] - .5*y[s])` reconstructs `x[s]` exactly, including
when the actuator receives a perturbation. Thus every tested history already
suffices for reconstruction. Increasing history length increases how far back
the simulator starts.

The hand-set rollout policy is `pi_hat(x) = 2.4*x2`. The simulator plant is the
true plant with an extra term `-2.4*x2` in its second coordinate. Under
`pi_hat`, these terms cancel so the simulator follows the unforced true plant.
This deliberate model mismatch makes frequent replanning from the fresh state
unstable and provides a controlled test of whether the stale-state roll-forward
restores stability. Each replanning call simulates `h-1` steps before taking
the next `ell` actions from the simulator. The fresh-state baseline starts
directly from the present state and always replans after one action.

The scaled Euclidean state norm is `||(x1/sqrt(10), x2)||_2`. In this norm
both true plants and both closed-loop simulators have a global state
contraction bound `rho = .5 + sqrt(.1)`. The scaled Jacobian of the plant
is `0.5 I + sqrt(.1) [[0,1],[c,0]]`, with `|c| <= 1`. The input gain
is 1, so the theorem uses `C = 1` and policy Lipschitz constant `L = 2.4`.
The output map has gain `sqrt(10)`. The plotted certificate fixes
`alpha = .5`, giving a target rate `sqrt(rho)`.

## What the outputs measure

- The certificate panel checks `Lambda_alpha(h, ell) < 1` from the
  pasted stale-state theory. A failed certificate leaves stability
  undecided at that rate.
- The stability panel uses the spectral radius of the chunk-boundary map,
  converted to a per-step rate. It advances the augmented history by
  `ell` steps using the same stale-state plan. The boundary matrix is exact
  for the linear system and is the Jacobian at zero for the nonlinear system.
  Here it also gives a global nonlinear sufficient condition: componentwise
  absolute differences of augmented histories are bounded by the linear
  boundary map. This follows because `|sin(a)-sin(b)| <= |a-b|` and all
  entries in the linear update and planning matrices are nonnegative.
  Thus a Schur boundary matrix implies global exponential incremental
  stability in both examples.
- The rollout curves compare nominal and randomly perturbed executions of
  the **same** controller, starting from a shared, plant-consistent warm-up.
  Actuator noise has standard deviation 0.02. The CSV records peak and
  last-20-step RMS state error in the scaled norm and the largest ratio
  of paired error to the theorem bound for each certified case.
- The CSV also reports summed absolute demonstration residual `j_demo`
  and summed observation tracking error `j_traj` against the full-state
  expert `u* = -0.2*x2`. Demonstration residuals are computed by
  replanning on the expert's own histories at the same chunk boundaries.
  Both trajectories are unperturbed for this imitation comparison.
  The runner checks the tracking bound on all certified cases.

This experiment isolates the mechanism in the theorem by fixing the
simulator and policy. The earlier `observability/` experiment varied history
for learned ridge policies. Extending this experiment to a fitted simulator
and policy would require verifying their contraction constants.

## Default-run results

| History length | Shortest stable chunk in both models | Shortest chunk certified at the fixed rate |
| ---: | ---: | ---: |
| 2 | 16 | 49 |
| 8 | 6 | 48 |
| 10 | 2 | 47 |
| 11 | 1 | 47 |
| 22 | 1 | 21 |
| 34 | 1 | 1 |

The sweep evaluated 19,600 combinations of model, history, executed chunk
length and seed. All 8,500 certified evaluations satisfied the paired
perturbation and imitation bounds. The largest observed ratio to the
paired perturbation bound was 0.730.

## Focused figures modeled on the pitfalls results

```sh
python3 observability2/focused.py
```

The [history plot](results/focused/overview_history.png) fixes one-action
execution. The [execution plot](results/focused/overview_execution.png) fixes
selected histories and varies execution length. Both average 40 paired
initial conditions over 200 steps. In each pair we give one copy an actuator
pulse of 0.02 at the first executed action. This directly changes the hidden
coordinate of the next state. Subsequent actions receive zero perturbation.
The plotted MSE measures the difference between the two copies of the same
controller. The separate expert-tracking quantities remain in the CSV.

Open circles mark the theorem's fixed-rate certificate. Red crosses indicate
an unstable boundary linearization at zero. For the nonlinear system, the
cross refers to local instability at the equilibrium. Individual finite
pulses from elsewhere can still give small errors. For example, at history 8
and chunk 1 the per-step linearization rate is 1.039, while the nonlinear
pulse MSE is only 6.28e-5. Every episode contributes to the mean.

The [bound plot](results/focused/impulse_bound.png) shows the maximum measured
error across the 40 pairs at each step against the pointwise bound
`Cbar * 0.02 * lambda^(t-1)`. It compares short history and long execution
(h=2, ell=50) with long history and one-action execution (h=34, ell=1).
Both are certified and yield pulse MSE around 4e-6 in each system.
One-action execution is already stable at h=11 in this construction.
The fixed-rate certificate requires h=34 for one-action execution.

The focused suite ran 20,400 paired episodes. All 6,800 episodes at the 170
certified model/history/chunk settings satisfied the pointwise perturbation
and cumulative imitation bounds. The largest observed ratio to the
perturbation bound in this suite was 0.675. The CSVs in
`results/focused/` include every episode and setting, plus time profiles for
the two cases shown in the bound plot. PNG and SVG versions are available.
