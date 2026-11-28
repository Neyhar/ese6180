# When does history remove the need for chunks?

We train a controller once, then vary how far back it starts its forecast and how many actions it executes before checking the sensor. The main outcome is the shortest chunk that makes disturbances decay.

## Two-state example

![Same controller and pulse, different histories and chunks](results/transition.png)

Each row uses a pulse of 0.02 from equilibrium and the same fitted linear-plant controller (seed 1118). A boundary rate below one means exponential stability of the linear closed loop.

| Readings | Actions per plan | Per-action boundary rate | State difference at action 200 |
|---:|---:|---:|---:|
| 2 | 1 | 1.337 | 1.68e23 |
| 2 | 2 | 0.961 | 8.15e-6 |
| 7 | 1 | 0.929 | 4.03e-9 |
| 27 | 1 | 0.865 | 2.00e-15 |

With two readings, the forecast starts one step in the past. The simulator reverses the sign of the hidden-state estimate in one step. The learned feedback gain is negative, so the command can reinforce a past disturbance. A two-action chunk makes its second command from the original forecast, before taking another disturbed reading. With more history, the forecast takes more contracting steps before producing its first command, reducing the disturbance's influence. Because the sign alternates with forecast age, history three is already stable, while histories four and six still require a chunk. Seven is the first history after which every larger tested history permits one-action control. At history 27 the theorem also certifies that setting.

## Five dimensions and two sensors

![Shortest stable and certified chunks](results/thresholds.png)

Solid lines show the shortest stable chunk from the closed-loop boundary calculation. Dashed lines show the theorem's shortest certified chunk at its fixed decay rate. For the sine plant, the same boundary matrix is the Jacobian at zero, so the calculated thresholds refer to local stability. Separate sine rollouts check the actual nonlinear response. Missing scalar-sensor points have too few readings to reconstruct the state.

| States | Expanding: stable one-action control from this history onward | Scalar: stable one-action control from this history onward | Expanding: first certified one-action history | Scalar: first certified one-action history |
|---:|---:|---:|---:|---:|
| 2 | 7 | 7 | 27 | 27 |
| 4 | 5 | 5 | 27 | 27 |
| 8 | 5 | 8 | 27 | 27 |
| 16 | 5 | 16 | 27 | 27 |
| 32 | 5 | 32 | 27 | 32 |

The expanding sensor shows the transition at all five dimensions. The scalar sensor needs one reading per state to reconstruct the older state. At 8, 16, and 32 states, one-action execution is already stable at the first history the scalar sensor can use. Those settings are rolled out as well. At history two the two-state test first stabilizes at a chunk of two actions, while the shortest certified chunk is 41. The measured transition and the sufficient guarantee both reach one action, at different histories.

## What is trained and what is supplied

- **Training.** Each of five seeds generates 128 recovery trajectories of 100 actions per dimension and plant variant. The full-state expert's clean label is −1.2 times the last state coordinate. We add a Gaussian probe of standard deviation 0.05 to the command actually applied. Ridge regression fits a scalar gain from the privileged last coordinate to the clean label. Deployment uses sensor readings only.
- **Simulator.** We supply a deliberately mismatched contracting model with a nominal pole of −0.8. Its update is −0.8 times the state, plus the applied command and 1.2 times the hidden coordinate in the last row. Under the fitted gain, the hidden-state pole is approximately −0.8. The model is held fixed during training and throughout the comparisons. This is a constructed stress test. The learner estimates the policy gain; the simulator is supplied.
- **Planning.** Recover the state at the oldest reading. The expanding sensor uses two readings. The scalar sensor uses one per state, repeatedly subtracting half the previous reading and dividing by the coupling. Forecast forward under the fitted gain and execute the requested number of predicted commands. The rollouts use 65-digit arithmetic to isolate the noiseless theorem from scalar reconstruction's sensitivity to rounding.
- **Scoring.** We search histories 2–48 and chunks 1–100 for every fit. For seed 1118, paired 200-action pulse rollouts check both plants and both sensors. Warm starts share the same 47-action expert history. Expert and zero-action baselines anchor the tracking scores. In the two-state example, the stable fitted controller at seven readings tracks slightly worse than zero action. The experiment demonstrates the stability mechanism, with limited evidence for useful expert tracking under this deliberately mismatched forecast.

## Reproduce

From the repository root, using the packages in requirements.txt:

```sh
python3 -B 'final simulations/run.py' --pilot
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B 'final simulations/run.py'
```

- [Configuration](results/config.json) and [fitted gains](results/fits.csv)
- [History thresholds and one-action boundary rates](results/thresholds.csv)
- [Pulse and expert-tracking summaries](results/cases.csv)
- [Step-by-step traces and theorem envelopes](results/pulses.csv)


## Learner performance and theorem certification

[Read the learner performance report](learner-performance.pdf). It includes the
direct action predictor from the Pitfalls-style study and a new planner that
fits both model coefficients and feedback gain. The new test compares tracking
against the expert at certified and uncertified settings.

Reproduce the learner report figures and the 680 fitted-planner rollouts:

    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B 'final simulations/learner_performance.py'
