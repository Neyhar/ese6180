"""Paired held-out rollout comparison; run from any working directory."""
import os
from pathlib import Path
import sys
import csv
import json
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ese618-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/Users/nball/ESE618')
sys.path[:0] = [str(ROOT / 'pitfalls'), str(ROOT)]
from aligned import demos, evaluate, stability
from pitfalls import challenging_pair
from model import LinearSystem, fit_policy

OUT = Path(__file__).resolve().parent
SEEDS = [618, 619, 620, 621, 622]
HS = [1, 2, 4, 8, 16]
R, WARMUP, STEPS = 2, 7, 200
A, _, K, _ = challenging_pair(.125)
rows = []
for seed in SEEDS:
    w = .01 * np.random.default_rng(seed + 10000).normal(size=(STEPS + WARMUP, 2))
    w[:WARMUP] = 0
    for obs, C in [('full', np.eye(2)), ('partial', np.array([[0., 1.]]))]:
        system = LinearSystem(A, np.eye(2), C)
        for regime in ['initial', 'narrow', 'persistent']:
            # Identical trajectories for all H; fixed target-eligible endpoints below.
            data = demos(system, K, regime, seed, max(HS))
            for H in HS:
                # Equal training-window starts across H, avoiding sample-count confounding.
                trimmed = [{key: value[:len(tr['u']) - max(HS) + H + (key != 'u')]
                            for key, value in tr.items()} for tr in data]
                policy, diag = fit_policy(trimmed, R, H)
                for ell in HS:
                    if ell > H:
                        continue
                    metrics = evaluate(system, K, policy, ell, STEPS + WARMUP, WARMUP, w)
                    rows.append(dict(seed=seed, observation=obs, data=regime,
                                     context=R, horizon=H, execution=ell,
                                     test_loss=metrics['tracking_rms']**2,
                                     **diag, **metrics, **stability(system, policy, ell, .01)))
with (OUT / 'metrics.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
(OUT / 'config.json').write_text(json.dumps(dict(seeds=SEEDS, horizons=HS, executions=HS,
    context=R, warmup=WARMUP, evaluation_steps=STEPS, mu=.125, evaluation_noise=.01,
    loss='mean_t ||x_learner(t)-x_expert(t)||_2^2; paired process disturbances',
    sample_seed=618, training_windows='same starts across all horizons'), indent=2))

colors = plt.cm.viridis(np.linspace(.08, .9, len(HS)))
for sample in [True, False]:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, obs in enumerate(['full', 'partial']):
        for j, regime in enumerate(['initial', 'narrow', 'persistent']):
            ax = axes[i, j]
            for H, color in zip(HS, colors):
                es, ys, lo, hi, unstable = [], [], [], [], []
                for ell in HS:
                    if ell > H: continue
                    g = [v for v in rows if v['observation'] == obs and v['data'] == regime
                         and v['horizon'] == H and v['execution'] == ell
                         and (not sample or v['seed'] == 618)]
                    vals = [v['test_loss'] for v in g]
                    es.append(ell); ys.append(np.median(vals)); lo.append(min(vals)); hi.append(max(vals))
                    unstable.append(any(not v['stable'] for v in g))
                ax.plot(es, ys, 'o-', color=color, label=f'H={H}', markersize=5)
                if not sample: ax.fill_between(es, lo, hi, color=color, alpha=.09)
                for e, y, bad in zip(es, ys, unstable):
                    if bad: ax.scatter(e, y, marker='x', color='red', s=65, zorder=5)
            ax.set_title(f'{obs} observation / {regime} data')
            ax.set_xscale('log', base=2); ax.set_yscale('log')
            ax.set_xticks(HS, [str(v) for v in HS]); ax.grid(alpha=.2)
            ax.axhline(.05**2, color='gray', linestyle=':', linewidth=1)
            if i == 1: ax.set_xlabel('Execution length ℓ (steps before replanning)')
            if j == 0: ax.set_ylabel('Test loss: mean squared tracking error')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .93), ncol=5)
    title = 'One held-out sample rollout (seed 618)' if sample else 'Five paired seeds: median loss; shading = min–max'
    fig.suptitle(title + '\nContext r=2; 200 test steps; red × = unstable; dotted line = RMS tolerance 0.05', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, .88])
    fig.savefig(OUT / ('sample_rollout_loss.png' if sample else 'five_seed_loss.png'), dpi=180)
    plt.close(fig)
print(f'Saved {len(rows)} evaluations and two figures to {OUT}')
