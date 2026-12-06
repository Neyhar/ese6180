"""Matched midterm-style learner comparisons on two linear plants."""
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
core = runpy.run_path(str(HERE / "run.py"))
np, plt, certificate = core["np"], core["plt"], core["certificate"]
S = core["SETTINGS"]
OUT = HERE / "results" / "two_systems"
SYSTEMS = {"weaker coupling": .05, "stronger coupling": .35}
CONTEXTS = tuple(range(2, 25))
DISPLAY_CONTEXTS = (2, 16)
EXPERT = -.2
B = np.array([0., 1.])
K = np.array([0., EXPERT])


def matrix(diagonal, coupling):
    return np.array([[diagonal, coupling], [coupling, diagonal]])


def train(A, seed):
    """Fit a shared diagonal, symmetric coupling and expert feedback from data."""
    rng, noise = np.random.default_rng(seed), np.random.default_rng(seed+100000)
    x = np.column_stack((rng.uniform(-1, 1, S.trajectories), np.zeros(S.trajectories)))
    states, applied, targets = [], [], []
    for _ in range(S.training_steps):
        states.append(x)
        label = x @ K
        targets.append(label)
        u = label + noise.normal(scale=S.probe_scale, size=len(x))
        applied.append(u)
        x = x @ A.T + u[:,None]*B
    states.append(x)
    x = np.concatenate(states[:-1])
    y = np.concatenate(states[1:]) - np.concatenate(applied)[:,None]*B
    design = np.column_stack((x.ravel(), x[:,::-1].ravel()))
    diagonal, coupling = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    xn = x[:,1]
    gain = (xn @ np.concatenate(targets))/(xn @ xn + S.ridge)
    fitted = matrix(diagonal,coupling)
    learned_k = np.array([0.,gain])
    simulator = fitted + np.outer(B,learned_k)
    rho = max(np.linalg.norm(A,2), np.linalg.norm(simulator,2))
    assert 0 < rho < 1
    return simulator, learned_k, rho, diagonal, coupling


def tests(A, zero=False):
    rng = np.random.default_rng(S.test_seed)
    amplitude = rng.uniform(-1,1,S.test_pairs if not zero else 1)
    x = np.column_stack((amplitude,np.zeros(len(amplitude))))
    if zero:
        x[:] = 0
    past = [x]
    for _ in range(max(CONTEXTS)-1):
        x = x @ A.T + (x @ K)[:,None]*B
        past.append(x)
    initial = x.copy()
    if not zero:
        initial[:,1] += rng.uniform(.0005,.0015,len(x))*rng.choice((-1,1),len(x))
        past[-1] = initial
    return np.stack(past,axis=1)


def deploy(A, history, h, ell, simulator=None, gain=None, *, baseline=None, pulse=0.):
    x = history[:,-1].copy()
    observations = history[:,:,0].copy()
    paths = []
    base = None
    if simulator is not None:
        base = np.linalg.matrix_power(simulator,h-1)
        forecast = np.vstack([gain @ np.linalg.matrix_power(simulator,j) @ base
                              for j in range(S.horizon)])
    for t in range(S.steps):
        if baseline=="expert":
            u = x @ K
        elif baseline=="zero":
            u = np.zeros(len(x))
        else:
            if t % ell == 0:
                first, second = observations[:,-h], observations[:,-h+1]
                older = np.column_stack((first,(second-A[0,0]*first)/A[0,1]))
                plan = older @ forecast.T
            u = plan[:,t%ell]
        x = x @ A.T + (u+(pulse if t==0 else 0.))[:,None]*B
        paths.append(x)
        observations = np.column_stack((observations,x[:,0]))
    return np.stack(paths,axis=1)


def spectral_rate(A, simulator, gain, h, ell):
    history = np.eye(2*h).reshape(h,2,2*h)
    predicted = np.linalg.matrix_power(simulator,h-1) @ history[0]
    for _ in range(ell):
        nxt = A @ history[-1] + B[:,None]*(gain @ predicted)
        history = np.concatenate((history[1:],nxt[None]))
        predicted = simulator @ predicted
    return max(abs(np.linalg.eigvals(history.reshape(2*h,2*h))))**(1/ell)


def write(name, rows):
    import csv
    with (OUT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def experiment():
    rows, fits, episodes = [], [], []
    for name, coupling in SYSTEMS.items():
        A = matrix(.5,coupling)
        history = tests(A)
        reference = deploy(A,history,2,1,baseline="expert")
        zero = deploy(A,history,2,1,baseline="zero")
        baseline_error = float(np.mean(np.sum((zero-reference)**2,axis=2)))
        pulse_history = tests(A,zero=True)
        for seed in S.seeds:
            sim, gain, rho, d, c = train(A,seed)
            entry, _ = certificate(2,1,gain[-1],rho)
            assert (entry<1)==(name=="weaker coupling")
            fits.append(dict(system=name,seed=seed,diagonal=d,coupling=c,gain=gain[-1],
                             rho=rho,lambda_at_h2_ell1=entry))
            grid = {(h,1) for h in CONTEXTS}
            grid |= {(h,ell) for h in DISPLAY_CONTEXTS for ell in S.executions}
            for h,ell in sorted(grid):
                lam,C = certificate(h,ell,gain[-1],rho)
                answer = deploy(A,history,h,ell,sim,gain)
                loss = np.sum((answer-reference)**2,axis=2).mean(axis=1)
                rate = spectral_rate(A,sim,gain,h,ell)
                ratio = ""
                if C is not None:
                    response = deploy(A,pulse_history,h,ell,sim,gain,pulse=.02)[0]
                    error = np.linalg.norm(response,axis=1)
                    bound = .02*C*np.sqrt(rho)**np.arange(S.steps)
                    ratio = float(max(error/bound))
                    assert ratio <= 1+1e-10
                info = dict(system=name,seed=seed,context=h,actions_executed=ell)
                rows.append(dict(**info,lambda_alpha=lam,certified=lam<1,per_action_rate=rate,
                                 stable=rate<1,tracking_mse=float(loss.mean()),zero_action_mse=baseline_error,
                                 mse_over_zero=float(loss.mean()/baseline_error),max_error_to_bound=ratio))
                episodes.extend(dict(**info,test_id=i,tracking_mse=v) for i,v in enumerate(loss,1))
    write("fits.csv",fits)
    write("metrics.csv",rows)
    write("test_episodes.csv",episodes)
    config = dict(systems=SYSTEMS, settings=asdict(S), contexts=CONTEXTS, fixed_contexts=DISPLAY_CONTEXTS,
                  expert_gain=EXPERT, measurement="x1", alpha=.5, pulse=.02,
                  training="recovery inputs only", deployment_context_warmup=max(CONTEXTS)-1)
    (OUT/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    return rows


def figures(rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["system"], row["context"], row["actions_executed"]
        groups[key].append(row)
    fig, axes = plt.subplots(1,2,figsize=(9.2,3.6),sharey=True,layout="constrained")
    for ax,name in zip(axes,SYSTEMS):
        y = [np.mean([r["mse_over_zero"] for r in groups[name,h,1]]) for h in CONTEXTS]
        ax.plot(CONTEXTS,y,color="#2878b5",lw=1.3)
        mark(ax,CONTEXTS,y,[groups[name,h,1] for h in CONTEXTS])
        ax.set(title=f"{name.capitalize()} (a = {SYSTEMS[name]:g})",xlabel="Context: sensor readings",
               xticks=[2,4,8,12,16,20,24])
    finish(fig,axes,"context")
    fig, axes = plt.subplots(1,2,figsize=(9.2,3.6),sharey=True,layout="constrained")
    for ax,name in zip(axes,SYSTEMS):
        for h,color in zip(DISPLAY_CONTEXTS,("#a44343","#2878b5")):
            cells = [groups[name,h,e] for e in S.executions]
            y = [np.mean([r["mse_over_zero"] for r in cell]) for cell in cells]
            ax.plot(S.executions,y,color=color,lw=1.3,label=f"Context {h}")
            mark(ax,S.executions,y,cells,color)
        ax.set(title=f"{name.capitalize()} (a = {SYSTEMS[name]:g})",xlabel="Actions executed before replanning",
               xscale="log",xticks=S.executions,xticklabels=S.executions)
    finish(fig,axes,"execution")


def mark(ax,x,y,cells,color="#2878b5"):
    for xx,yy,cell in zip(x,y,cells):
        state = (all(r["certified"] for r in cell),all(r["stable"] for r in cell))
        certified,stable = state
        if not stable:
            ax.scatter(xx,yy,c="#a44343",marker="x",s=45,zorder=4)
        else:
            ax.scatter(xx,yy,facecolor=color if certified else "white",edgecolor=color,s=26, zorder=4)


def finish(fig,axes,name):
    for ax in axes:
        ax.axhline(1,color="#777777",ls="--",lw=.8)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Expert-tracking MSE / zero-action MSE")
    from matplotlib.lines import Line2D
    handles, _ = axes[0].get_legend_handles_labels()
    for face, label in (("#333333", "Condition passes"), ("white", "Condition fails")):
        handles.append(Line2D([], [], marker="o", linestyle="none", color="#333333",
                              markerfacecolor=face, label=label))
    axes[0].legend(handles=handles, fontsize=8, ncol=2)
    core["save"](fig,OUT,name)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    rows = experiment()
    figures(rows)
    print(f"{len(rows)} settings across seeds, {sum(r['certified'] for r in rows)} certified, "
          f"{sum(not r['stable'] for r in rows)} unstable")
