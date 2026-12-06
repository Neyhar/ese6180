"""Adapt the active pitfalls training and evaluation protocol to the cyclic plants."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from pitfalls.coupled.experiment import Settings, score_errors, test_states, wants_diagnostic
from .run import DIMENSIONS, plant, write

SETTINGS = Settings(dimensions=DIMENSIONS)


def collect(n, nonlinear, seed, training, settings):
    rng = np.random.default_rng(seed + 100000)
    x = np.zeros((settings.trajectories, n))
    x[:, 0] = np.random.default_rng(seed).uniform(-1, 1, len(x))
    states, actions = [x], []
    for _ in range(settings.actual_training_steps):
        u = -.2 * x[:, -1]
        if training == "recovery":
            u = u + settings.probe_scale * rng.normal(size=len(x))
        x = plant(x, u, nonlinear)
        states.append(x)
        actions.append(u)
    states, actions = np.stack(states, axis=1), np.stack(actions, axis=1)
    times = np.arange(settings.warmup, actions.shape[1] - settings.horizon + 1)
    x = states[:, times].reshape(-1, n)
    targets = []
    for _ in range(settings.horizon):
        u = -.2 * x[:, -1]
        targets.append(u)
        x = plant(x, u, nonlinear)
    return states, actions, times, np.column_stack(targets)


def feature(states, actions, times, h, visible):
    y = states[:, times[:, None] + np.arange(1-h, 1), :visible]
    u = actions[:, times[:, None] + np.arange(1-h, 0)]
    return np.concatenate((y.reshape(u.shape[0]*len(times), h*visible),
                           u.reshape(u.shape[0]*len(times), h-1)), axis=1)


def warmup(initial, nonlinear, length):
    # x_n is the farthest coordinate from x_1 in the sensing chain.
    x = np.zeros_like(initial)
    x[:, 0] = initial[:, 0]
    states, actions = [x], []
    for _ in range(length):
        u = -.2 * x[:, -1]
        x = plant(x, u, nonlinear)
        states.append(x)
        actions.append(u)
    x = states[-1].copy()
    x[:, 1:] += initial[:, 1:]
    states[-1] = x
    return np.stack(states, axis=1), np.stack(actions, axis=1)


def deploy(states, actions, steps, nonlinear, weights=None, h=1, visible=1, ell=1, zero=False):
    history = states[:, -h:, :visible].copy()
    past = actions[:, -(h-1):].copy() if h > 1 else actions[:, :0].copy()
    x = states[:, -1]
    paths = []
    for k in range(steps):
        if weights is None:
            u = np.zeros(len(x)) if zero else -.2 * x[:, -1]
        else:
            j = k % ell
            if j == 0:
                plan = np.concatenate((history.reshape(len(x), -1), past), axis=1) @ weights[:, :ell]
            u = plan[:, j]
        with np.errstate(over="ignore", invalid="ignore"):
            x = plant(x, u, nonlinear)
        paths.append(x)
        history = np.concatenate((history[:, 1:], x[:, None, :visible]), axis=1)
        if h > 1:
            past = np.concatenate((past[:, 1:], u[:, None]), axis=1)
    return np.stack(paths, axis=1)


def errors(paths, reference):
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.sum((paths-reference)**2, axis=2)
    return np.where(np.isfinite(values), values, np.inf)


def main():
    settings = SETTINGS
    output = Path(__file__).parent / "results" / "pitfalls_learner"
    output.mkdir(parents=True, exist_ok=True)
    metrics, baselines, test_records = [], [], []
    for n in settings.dimensions:
        records, initial = test_states(n, settings.test_pairs, settings.test_seed)
        initial = initial[:, ::-1]
        test_records.extend(dict(row, state=json.dumps(x.tolist())) for row, x in zip(records, initial))
        names = np.array([row["suite"] for row in records])
        for nonlinear in (False, True):
            starts, inputs = warmup(initial, nonlinear, settings.warmup)
            reference = deploy(starts, inputs, settings.steps, nonlinear)
            far = slice(1, 2)
            long_ref = deploy(starts[far], inputs[far], settings.long_steps, nonlinear)
            for zero in (False, True):
                paths = deploy(starts, inputs, settings.steps, nonlinear, zero=zero)
                scores, _ = score_errors(errors(paths, reference), names)
                baselines.append(dict(n=n, nonlinear=nonlinear, controller="zero" if zero else "expert", **scores))
            for training in ("narrow", "recovery"):
                for seed in settings.seeds:
                    data, applied, times, targets = collect(n, nonlinear, seed, training, settings)
                    for sensor, visible in (("expanding", n-1), ("scalar", 1)):
                        for h in settings.histories(n):
                            X = feature(data, applied, times, h, visible)
                            gram = X.T @ X
                            gram.flat[::len(gram)+1] += settings.ridge
                            weights = solve(gram, X.T @ targets, assume_a="pos")
                            train_mse = np.mean((X @ weights[:, 0] - targets[:, 0])**2)
                            for ell in settings.executions:
                                paths = deploy(starts, inputs, settings.steps, nonlinear, weights, h, visible, ell)
                                scores, episode_means = score_errors(errors(paths, reference), names)
                                long_mse = ""
                                horizon = 1 if ell == 1 else settings.horizon
                                if wants_diagnostic(n, h, horizon, ell, settings):
                                    long_paths = deploy(starts[far], inputs[far], settings.long_steps,
                                                        nonlinear, weights, h, visible, ell)
                                    long_mse = errors(long_paths, long_ref).mean()
                                metrics.append(dict(n=n, nonlinear=nonlinear, training=training, seed=seed,
                                                    sensor=sensor, history=h, horizon=settings.horizon,
                                                    execution=ell, training_mse=train_mse, **scores,
                                                    worst_episode_mse=max(episode_means[names != "support"]),
                                                    long_sample_mse=long_mse))
            print(f"Completed n={n}, sine={nonlinear}", flush=True)
        write(output / "metrics.csv", metrics)
        write(output / "baselines.csv", baselines)
        write(output / "test_states.csv", test_records)
    config = dict(asdict(settings), family="cyclic", warmup=settings.warmup,
                  contexts={n: settings.histories(n) for n in settings.dimensions},
                  recovery_probe="scalar Gaussian perturbation added to applied action",
                  deployment_jump="same physical x_n or distributed x_2..x_n jump for both sensors")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
