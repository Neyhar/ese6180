from pathlib import Path
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
d=list(csv.DictReader((root/'data/observability_metrics.csv').open()))
d=[v for v in d if v['policy']=='chunk' and v['dimension']=='10' and v['observability_index']=='4']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(7.1,2.25),layout='constrained')
for r,color,marker in [(3,'#b34332','s'),(4,'#176891','o')]:
    x=np.array([1,2,4,8,16])
    g={e:[v for v in d if int(v['context'])==r and int(v['execution'])==e] for e in x}
    means=np.array([np.mean([float(v['tail_mse']) for v in g[e]]) for e in x])
    finite=np.isfinite(means)
    axs[0].plot(x,np.where(finite,means,np.nan),marker=marker,color=color,label=f'Context r = {r}')
    if not finite.all():
        axs[0].scatter(x[~finite],np.full(sum(~finite),.012),marker='x',s=45,color=color,zorder=5)
    values=np.array([[float(v['per_step_rate']) for v in g[e]] for e in x])
    rates=values.mean(axis=1)
    axs[1].plot(x,rates,marker=marker,color=color,label=f'Context r = {r}')
    axs[1].fill_between(x,values.min(axis=1),values.max(axis=1),color=color,alpha=.2)
axs[0].set(yscale='log',ylabel='Tail tracking MSE per coordinate',ylim=(4e-6,.025),title='(a) Tracking under shared disturbances')
axs[0].text(4,.017,'× rollout failure',fontsize=8,color='#b34332')
axs[0].legend(loc='lower right',fontsize=8,frameon=False)
axs[1].axhline(1,color='#555555',linestyle='--',linewidth=1)
axs[1].set(ylabel='Per-step spectral rate',ylim=(.96,1.36),title='(b) Exact lifted stability calculation')
axs[1].text(9,1.013,'stability threshold',fontsize=8)
for ax in axs:
    ax.set(xlabel='Executed actions before replanning ℓ',xticks=[1,2,4,8,16])
    ax.grid(alpha=.2)
fig.savefig(root/'figures/context_execution.pdf')
fig.savefig(root/'figures/context_execution.png',dpi=220)
