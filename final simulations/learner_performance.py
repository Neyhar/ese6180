"""Score data-trained learners against the expert and audit a fitted planner's certificate."""
import csv
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
core = runpy.run_path(str(HERE / "run.py"))
np, mp, plt = core["np"], core["mp"], core["plt"]
certificate, transition, reconstruct, write, save = (
    core[key] for key in ("certificate", "transition", "reconstruct_scalar", "write", "save")
)
from observability2.dimensions.learner import collect

SETTINGS = core["SETTINGS"]
STEPS = 200


def fit(n, sine, seed):
    states, actions, times, expert_commands = collect(n, sine, seed, "recovery", SETTINGS)
    x = states[:, :-1]
    neighbor = np.roll(x, -1, axis=-1)
    if sine:
        neighbor[..., -1] = np.sin(np.sqrt(10)*x[..., 0])/np.sqrt(10)
    target = states[:, 1:].copy()
    target[..., -1] -= actions
    design = np.column_stack((x.ravel(), neighbor.ravel()))
    diagonal, coupling = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    hidden = states[:, times, -1].ravel()
    g = (hidden @ expert_commands[:, 0]) / (hidden @ hidden + SETTINGS.ridge)
    # The policy acts on only the final coordinate of the fitted simulator.
    rho = max(.5 + np.sqrt(.1), max(abs(diagonal), abs(diagonal+g))+abs(coupling))
    assert rho < 1
    return diagonal, coupling, g, rho


def warmup(n, sine, start, a, half, expert):
    rng = np.random.default_rng(740+n)
    x = [mp.mpf(0)]*n if start=="equilibrium" else [mp.mpf(float(v)) for v in rng.normal(size=n)]
    history = [x]
    for _ in range(core["HM"]-1):
        probe = 0 if start=="equilibrium" else mp.mpf(float(rng.normal(scale=.05)))
        x = transition(x, expert*x[-1]+probe, sine, half, a)
        history.append(x)
    return history


def run_case(n, sine, sensor, h, ell, fitted, history):
    diagonal, coupling, g, rho = fitted
    half, a = mp.mpf(".5"), mp.sqrt(mp.mpf(".1"))
    expert_gain, pulse = mp.mpf("-.2"), mp.mpf(".02")
    d, c, g = (mp.mpf(float(v)) for v in (diagonal, coupling, g))
    visible = 1 if sensor=="scalar" else n-1
    states = [history[-1]]*2
    readings = [[x[:visible] for x in history] for _ in states]
    ref = zero = history[-1]
    total = baseline = mp.mpf(0)
    paired_error = []
    plans = [None, None]
    for t in range(STEPS):
        for i, x in enumerate(states):
            if t % ell == 0:
                oldest = readings[i][-h:]
                if sensor=="scalar":
                    pred = reconstruct([y[0] for y in oldest[:n]], a, half)
                else:
                    pred = oldest[0]+[(oldest[1][-1]-half*oldest[0][-1])/a]
                for _ in range(h-1):
                    pred = model_step(pred, d, c, g, sine, a)
                plans[i] = pred
            pred = plans[i]
            u = g*pred[-1]
            if i==1 and t==0:
                u += pulse
            states[i] = transition(x, u, sine, half, a)
            readings[i].append(states[i][:visible])
            plans[i] = model_step(pred, d, c, g, sine, a)
        disturbance = pulse if t==0 else 0
        ref = transition(ref, expert_gain*ref[-1]+disturbance, sine, half, a)
        zero = transition(zero, disturbance, sine, half, a)
        total += mp.fsum((x-y)**2 for x,y in zip(states[1], ref))
        baseline += mp.fsum((x-y)**2 for x,y in zip(zero, ref))
        paired_error.append(float(mp.sqrt(mp.fsum((x-y)**2 for x,y in zip(*states)))))
    lam, constant = certificate(h, ell, float(g), rho)
    measured = np.asarray(paired_error)
    ratio = "" if constant is None else float(max(
        measured / (constant*float(pulse)*np.sqrt(rho)**np.arange(STEPS))))
    if constant is not None:
        assert ratio <= 1+1e-10
    assert np.isfinite(measured).all()
    return dict(lambda_gain=lam, condition_met=constant is not None,
                tracking_mse=float(total/STEPS), zero_action_mse=float(baseline/STEPS),
                tracking_ratio=float(total/baseline), end_distance=measured[-1],
                max_error_to_bound=ratio)


def model_step(x, diagonal, coupling, gain, sine, a):
    wrap = a*mp.sin(x[0]/a) if sine else x[0]
    return [diagonal*l+coupling*r for l,r in zip(x,x[1:])] + [
        (diagonal+gain)*x[-1]+coupling*wrap
    ]


def experiment():
    rows = []
    with mp.workdps(65):
        a, half, teacher = mp.sqrt(mp.mpf(".1")), mp.mpf(".5"), mp.mpf("-.2")
        for n in SETTINGS.dimensions:
            for sine in (False, True):
                histories = {start:warmup(n,sine,start,a,half,teacher)
                             for start in ("equilibrium", "warm")}
                for seed in SETTINGS.seeds:
                    fitted = fit(n,sine,seed)
                    d,c,g,rho = fitted
                    for sensor, minimum in (("expanding",2),("scalar",n)):
                        first = next(h for h in range(minimum,core["HM"]+1)
                                     if certificate(h,1,g,rho)[0]<1)
                        chunk = next(e for e in range(1,core["EM"]+1)
                                     if certificate(minimum,e,g,rho)[0]<1)
                        settings = {(minimum,1),(first,1),(minimum,chunk)}
                        if first > minimum:
                            settings.add((first-1,1))
                        for h,ell in sorted(settings):
                            for start,history in histories.items():
                                result = run_case(n,sine,sensor,h,ell,fitted,history)
                                rows.append(dict(n=n,nonlinear=sine,seed=seed,sensor=sensor,start=start,
                                                 h=h,ell=ell,diagonal=d,coupling=c,gain=g,rho=rho,**result))
            print(f"Finished {n} states", flush=True)
    write("learner_certificate_tracking.csv",rows)
    return rows


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot_direct():
    root = core["ROOT"] / "observability2" / "dimensions" / "results" / "pitfalls_learner"
    rows = read(root/"metrics.csv")
    zero = {(r["n"],r["nonlinear"]):float(r["farthest_hidden_mse"])
            for r in read(root/"baselines.csv") if r["controller"]=="zero"}
    fig, axes = plt.subplots(2, 2, figsize=(9,5.2), sharex=True, sharey=True, layout="constrained")
    for ax,sine,sensor in zip(axes.flat,("False",)*2+("True",)*2,("expanding","scalar")*2):
        for n in SETTINGS.dimensions:
            selected = [r for r in rows if (r["n"],r["nonlinear"],r["training"],r["sensor"],r["history"])
                        == (str(n),sine,"recovery",sensor,str(n))]
            points = [np.mean([float(r["farthest_hidden_mse"])/zero[str(n),sine]
                               for r in selected if int(r["execution"])==e])
                      for e in SETTINGS.executions]
            assert np.isfinite(points).all()
            ax.plot(SETTINGS.executions,points,"o-",ms=3,label=f"{n} states")
        ax.axhline(1,color="#666666",ls="--",lw=.85)
        ax.set(title=f"{'Sine' if sine=='True' else 'Linear'}, {sensor} sensor",
               xscale="log",xticks=SETTINGS.executions,xticklabels=SETTINGS.executions)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7, ncol=2)
    fig.supxlabel("Actions executed before replanning (context equals dimension)")
    fig.supylabel("Expert-tracking MSE / zero-action MSE")
    save(fig,core["RESULTS"],"direct_learner_expert")


def plot_certificate(rows):
    fig,axes = plt.subplots(2,2,figsize=(9,5.6),sharex=True,sharey=True,layout="constrained")
    # One-action runs isolate changes in context. Certified chunks are saved separately.
    for ax,sensor,start in zip(axes.flat,("expanding","scalar")*2,("equilibrium",)*2+("warm",)*2):
        for j,n in enumerate(SETTINGS.dimensions):
            group = [r for r in rows if (r["n"],r["sensor"],r["start"],r["ell"]) == (n,sensor,start,1)]
            for k,(passed,color,label) in enumerate(((False,"#a44343","Condition fails"),(True,"#2878b5","Condition passes"))):
                points=[r["tracking_ratio"] for r in group if r["condition_met"]==passed]
                ax.scatter(j+(k-.5)*.26+np.linspace(-.08,.08,len(points)),points,
                           c=color,s=17,alpha=.55,label=label if j==0 else None)
        ax.axhline(1,color="#666666",ls="--",lw=.85)
        ax.set(title=f"{sensor.capitalize()} sensor · {start} start",yscale="log",
               xticks=range(len(SETTINGS.dimensions)),xticklabels=SETTINGS.dimensions)
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel("Number of states")
    fig.supylabel("Expert-tracking MSE / zero-action MSE")
    save(fig,core["RESULTS"],"learned_planner_certificate_tracking")


def plot_chunks(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True, layout="constrained")
    for ax, start in zip(axes, ("equilibrium", "warm")):
        for j,sensor in enumerate(("expanding","scalar")):
            count = 0
            for n in SETTINGS.dimensions:
                for sine in (False, True):
                    for seed in SETTINGS.seeds:
                        group = [r for r in rows if (r["n"],r["nonlinear"],r["seed"],r["sensor"],r["start"])
                                 == (n,sine,seed,sensor,start)]
                        short = min(r["h"] for r in group)
                        one = next(r for r in group if r["h"]==short and r["ell"]==1)
                        chunk = next((r for r in group if r["h"]==short and r["ell"]>1),None)
                        if chunk is None:
                            continue
                        assert not one["condition_met"] and chunk["condition_met"]
                        ax.plot([j-.22,j+.22],[one["tracking_ratio"],chunk["tracking_ratio"]],
                                color="#777777", alpha=.22, lw=.7)
                        ax.scatter(j-.22,one["tracking_ratio"],color="#a44343",s=9,alpha=.45)
                        ax.scatter(j+.22,chunk["tracking_ratio"],color="#2878b5",s=9,alpha=.45)
                        count += 1
            assert count > 0
        ax.axhline(1,color="#666666",ls="--",lw=.85)
        ax.set(title=f"{start.capitalize()} start",yscale="log",
               xticks=[-.22,.22,.78,1.22],
               xticklabels=["Expanding\nOne action","Expanding\nCertified chunk",
                            "Scalar\nOne action","Scalar\nCertified chunk"])
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Expert-tracking MSE / zero-action MSE")
    save(fig,core["RESULTS"],"learned_planner_chunk_tracking")


if __name__ == "__main__":
    import sys
    plot_direct()
    if "--plot-only" in sys.argv:
        results = read(core["RESULTS"]/"learner_certificate_tracking.csv")
        for row in results:
            for key in ("n","seed","h","ell"):
                row[key] = int(row[key])
            for key in ("nonlinear","condition_met"):
                row[key] = row[key] == "True"
            row["tracking_ratio"] = float(row["tracking_ratio"])
    else:
        results = experiment()
    plot_certificate(results)
    plot_chunks(results)
    print(f"{len(results)} test runs, {sum(r['condition_met'] for r in results)} certified",flush=True)
