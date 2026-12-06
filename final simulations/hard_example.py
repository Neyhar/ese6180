"""Midterm tracking sweeps and delay certificates on scaled Pitfalls hard pairs."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import runpy

HERE = Path(__file__).resolve().parent
core = runpy.run_path(str(HERE / "run.py"))
np, plt, certificate = core["np"], core["plt"], core["certificate"]
from scipy.linalg import solve
from pitfalls.coupled.experiment import Settings, test_states
from pitfalls.coupled.system import higher_dimensional_pair

S = Settings()
OUT = HERE / "results" / "hard_example"
REFERENCE = 40
HISTORIES = (24, 32, REFERENCE, 48, 56, 64)
CASES = {f"{'sine' if sine else 'linear'}_{'pass' if scale==.59 else 'fail'}": (sine, scale)
         for sine in (False,True) for scale in (.59,.62)}


def plant(x, u, A, epsilon):
    y = x @ A.T + u
    y[:,0] += epsilon*np.sin(x[:,0])
    return y


def expert(x, K, epsilon):
    u = x @ K.T
    u[:,0] -= epsilon*np.sin(x[:,0])
    return u


def system(n, scale, sine):
    A1,A2,_,_,C = higher_dimensional_pair(n)
    F = np.zeros_like(A1)
    F[-1,-1] = .75
    A, other = scale*A1,scale*A2
    K, other_K = F-A,F-other
    epsilon = .01 if sine else 0.
    np.testing.assert_allclose((K-other_K) @ C.T, 0)
    assert all(max(abs(np.linalg.eigvals(T)))>1 for T in (A+other_K,other+K))
    assert np.linalg.norm(A,2)+epsilon < 1 and np.linalg.norm(other,2)+epsilon < 1
    return A, K, epsilon, A1, F


def train(n, A, K, epsilon, basis, F, seed, last_history):
    """Share training trajectories between the direct and structured learners."""
    rng = np.random.default_rng(seed+100000)
    x = np.zeros((S.trajectories,n))
    x[:,-1] = np.random.default_rng(seed).uniform(-1,1,len(x))
    states, inputs, labels = [x], [], []
    for _ in range(S.training_steps):
        target = expert(x,K,epsilon)
        u = target + S.probe_scale*rng.normal(size=x.shape)
        x = plant(x,u,A,epsilon)
        states.append(x)
        inputs.append(u)
        labels.append(target)
    xp = np.stack(states[:-1],axis=1)
    u = np.stack(inputs,axis=1)
    y = np.stack(states[1:],axis=1)-u
    g = xp.reshape(-1,n)
    feature = g @ basis.T
    sin = np.zeros_like(g)
    sin[:,0] = np.sin(g[:,0])
    design = np.column_stack((feature.ravel(),sin.ravel())) if epsilon else feature.ravel()[:,None]
    coeff = np.linalg.lstsq(design,y.ravel(),rcond=None)[0]
    fitted_A = coeff[0]*basis
    fitted_sine = coeff[1] if epsilon else 0
    # Learn the linear expert and its sine correction jointly from clean labels.
    z = np.column_stack((g,sin[:,0])) if epsilon else g
    gram = z.T @ z
    gram.flat[::len(gram)+1] += S.ridge
    coeff = solve(gram,z.T @ np.stack(labels,axis=1).reshape(-1,n),assume_a="pos")
    fitted_K = coeff[:n].T
    fitted_sine_policy = coeff[-1] if epsilon else np.zeros(n)
    closed_A = fitted_A+fitted_K
    residual = fitted_sine_policy.copy()
    residual[0] += fitted_sine
    rho = max(np.linalg.norm(A,2)+epsilon,np.linalg.norm(closed_A,2)+np.linalg.norm(residual))
    L = np.linalg.norm(fitted_K,2)+np.linalg.norm(fitted_sine_policy)
    assert rho < 1
    times = np.arange(last_history-1,S.training_steps-S.horizon+1)
    clean = xp[:,times].reshape(-1,n)
    targets = []
    for _ in range(S.horizon):
        targets.append(expert(clean,K,epsilon))
        clean = clean @ F.T
    return xp,u,times,np.concatenate(targets,axis=1),(fitted_K,fitted_sine_policy,closed_A,residual,rho,L)


def fit_direct(x,u,times,target,h):
    y = x[:,times[:,None]+np.arange(1-h,1),-1]
    past = u[:,times[:,None]+np.arange(1-h,0)]
    design = np.concatenate((y.reshape(-1,h),past.reshape(len(x)*len(times),-1)),axis=1)
    gram = design.T @ design
    gram.flat[::len(gram)+1] += S.ridge
    return solve(gram,design.T @ target,assume_a="pos")


def reconstruct_map(A):
    n=len(A)
    C=np.eye(n)[-1:]
    powers=[C @ np.linalg.matrix_power(A,k) for k in range(n)]
    inverse=np.linalg.inv(np.concatenate(powers))
    return inverse,powers


def initial_history(A,K,epsilon,warmup,pulse=False):
    n=len(A)
    _, test = test_states(n,S.test_pairs,S.test_seed)
    test = test[1::3] # same 40 farthest-hidden cases as the midterm chart
    x = np.zeros((1 if pulse else len(test),n))
    if not pulse:
        x[:,-1] = test[:,-1]*.75**(-warmup)
    states, cmds = [x], []
    for t in range(warmup):
        u = expert(x,K,epsilon)
        if t==warmup-1 and not pulse:
            u += np.column_stack((test[:,:-1],np.zeros(len(test))))
        x = plant(x,u,A,epsilon)
        states.append(x)
        cmds.append(u)
    if not pulse:
        np.testing.assert_allclose(x,test,atol=1e-10)
    return np.stack(states,axis=1),np.stack(cmds,axis=1)


def predict_from_history(y,u,h,ell,observer,fit):
    inv,powers = observer
    n=len(inv)
    first = y.shape[1]-h
    readings = y[:,first:first+n].copy()
    for i in range(1,n):
        for j in range(i):
            readings[:,i] -= u[:,first+j] @ powers[i-j-1].ravel()
    x = readings @ inv.T
    K,sine,F,residual,*_ = fit
    for _ in range(h-1):
        x = x @ F.T + np.sin(x[:,:1])*residual
    commands = []
    for _ in range(ell):
        commands.append(x @ K.T + np.sin(x[:,:1])*sine)
        x = x @ F.T + np.sin(x[:,:1])*residual
    return np.stack(commands,axis=1)


def deploy(A,K,epsilon,history,h=1,ell=1,*,weights=None,fit=None,observer=None,
           baseline=None,pulse=False):
    states, initial_commands=history
    x=states[:,-1].copy()
    y=states[:,:,-1].copy()
    u=initial_commands.copy()
    trajectory=[]
    for t in range(S.steps):
        if baseline=="expert":
            cmd=expert(x,K,epsilon)
        elif baseline=="zero":
            cmd=np.zeros_like(x)
        else:
            k=t%ell
            if k==0:
                if weights is not None:
                    past=u[:,-h+1:].reshape(len(x),-1) if h>1 else u[:,:0].reshape(len(x),0)
                    features=np.column_stack((y[:,-h:],past))
                    plan=(features @ weights[:,:ell*len(A)]).reshape(len(x),ell,len(A))
                else:
                    plan=predict_from_history(y,u,h,ell,observer,fit)
            cmd=plan[:,k].copy()
        if pulse and t==0:
            cmd[:,0]+=.02
        with np.errstate(over="ignore",invalid="ignore"):
            x=plant(x,cmd,A,epsilon)
        trajectory.append(x)
        y=np.column_stack((y,x[:,-1]))
        u=np.concatenate((u,cmd[:,None]),axis=1)
    return np.stack(trajectory,axis=1)


def local_direct_rate(A, epsilon, weights, h, ell):
    """Exact chunk Jacobian at zero in simulated state and controller memory."""
    n=len(A)
    ny=h-1
    d=n+ny+n*ny
    M=np.eye(d)
    x, y, u=M[:n],M[n:n+ny],M[n+ny:].reshape(ny,n,d)
    feature=np.concatenate((y,x[-1:],u.reshape(ny*n,d)))
    plan=(weights[:,:ell*n].T @ feature).reshape(ell,n,d)
    J=A.copy()
    J[0,0]+=epsilon
    for cmd in plan:
        next_x=J @ x+cmd
        if ny:
            y=np.concatenate((y[1:],x[-1:]))
            u=np.concatenate((u[1:],cmd[None]))
        x=next_x
    boundary=np.concatenate((x,y,u.reshape(ny*n,d)))
    return max(abs(np.linalg.eigvals(boundary)))**(1/ell)


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run():
    rows=[]
    for case,(sine,scale) in CASES.items():
        for n in S.dimensions:
            A,K,eps,basis,F=system(n,scale,sine)
            obs=reconstruct_map(A)
            histories=S.histories(n)
            model_history=sorted({*range(n,n+3),*(h for h in (4,8,16,*HISTORIES) if h>=n)})
            direct_start=initial_history(A,K,eps,S.max_context-1)
            structured_start=initial_history(A,K,eps,max(model_history)-1)
            zero_start=initial_history(A,K,eps,max(model_history)-1,pulse=True)
            baselines={}
            for label,start in (("direct",direct_start),("structured",structured_start)):
                ref=deploy(A,K,eps,start,baseline="expert")
                zero=deploy(A,K,eps,start,baseline="zero")
                baselines[label]=(ref,np.mean(np.sum((zero-ref)**2,axis=2)))
            for seed in S.seeds:
                data,applied,times,targets,fit=train(n,A,K,eps,basis,F,seed,S.max_context)
                rho,L=fit[-2:]
                ref_lambda=certificate(REFERENCE,1,L,rho)[0]
                assert (ref_lambda<1)==(scale==.59)
                for label,hist,execution_context,start in (
                    ("direct",histories,n,direct_start),("structured",model_history,REFERENCE,structured_start)):
                    reference,zero=baselines[label]
                    for h in hist:
                        weights=fit_direct(data,applied,times,targets,h) if label=="direct" else None
                        for ell in (S.executions if h==execution_context else (1,)):
                            ans=deploy(A,K,eps,start,h,ell,weights=weights,fit=fit,observer=obs)
                            with np.errstate(over="ignore",invalid="ignore"):
                                error=np.sum((ans-reference)**2,axis=2)
                            loss=float(np.mean(np.where(np.isfinite(error),error,np.inf)))
                            lam, bound, ratio, rate = "", None, "", ""
                            if label=="structured":
                                lam,bound=certificate(h,ell,L,rho)
                                if bound is not None:
                                    response=deploy(A,K,eps,zero_start,h,ell,fit=fit,observer=obs,pulse=True)
                                    envelope=.02*bound*np.sqrt(rho)**np.arange(S.steps)
                                    ratio=float(max(np.linalg.norm(response[0],axis=1)/envelope))
                                    assert np.isfinite(ratio) and ratio<=1+1e-9
                            else:
                                rate=local_direct_rate(A,eps,weights,h,ell)
                            rows.append(dict(case=case,n=n,seed=seed,learner=label,h=h,ell=ell,
                                             tracking_mse=loss,zero_mse=zero,mse_over_zero=loss/zero,
                                             reference_lambda=ref_lambda,lambda_alpha=lam,
                                             certificate_passes="" if lam=="" else lam<1,
                                             local_rate=rate,max_error_to_bound=ratio,rho=rho,L=L))
            print(f"Finished {case}, n={n}",flush=True)
            write("metrics.csv",rows)
    config=dict(cases=CASES,dimensions=S.dimensions,seeds=S.seeds,episodes=S.test_pairs,
                scored_actions=S.steps,trajectories=S.trajectories,training_actions=S.training_steps,
                probe_std=S.probe_scale,prediction_horizon=S.horizon,execution=S.executions,
                reference_context=REFERENCE,reference_execution=1,alpha=.5,sine_amplitude=.01)
    (OUT/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    return rows


def plots(rows):
    from matplotlib.lines import Line2D
    groups=defaultdict(list)
    for row in rows:
        groups[row["case"],row["learner"],int(row["n"]),int(row["h"]),int(row["ell"])].append(row)
    limits = {}
    for label in ("direct","structured"):
        for col in (0,1):
            values = [np.mean([float(r["tracking_mse"]) for r in rows])
                      for (_,learner,n,h,ell),rows in groups.items()
                      if learner==label and (ell==1 if col==0 else h==(n if label=="direct" else REFERENCE))]
            lo,hi = min(values),max(values)
            assert np.isfinite(hi) and lo>0
            limits[label,col] = (lo/1.7,hi*1.7)
    for case in CASES:
        fig,axes=plt.subplots(2,2,figsize=(10.4,6.8),layout="constrained")
        for row,label in enumerate(("direct","structured")):
            for col,sweep in enumerate(("history","execution")):
                ax=axes[row,col]
                for n in S.dimensions:
                    keys=sorted(k for k in groups if k[:3]==(case,label,n) and
                                (k[4]==1 if col==0 else k[3]==(n if row==0 else REFERENCE)))
                    xs=[k[3+col] for k in keys]
                    ys=[np.mean([float(r["tracking_mse"]) for r in groups[k]]) for k in keys]
                    line,=ax.plot(xs,ys,label=f"{n} states",lw=1.35)
                    for k,x,y in zip(keys,xs,ys):
                        cell=groups[k]
                        fails=any(float(r["local_rate"])>=1 for r in cell if r["local_rate"]!="")
                        certified=all(str(r["certificate_passes"])=="True" for r in cell)
                        if fails:
                            ax.scatter(x,y,marker="x",s=35,color="#b22222",zorder=5)
                        else:
                            ax.scatter(x,y,marker="o",s=21,edgecolor=line.get_color(),
                                       facecolor="white" if row and not certified else line.get_color())
                    if row==0 and col==0:
                        ax.axvline(n,ls=":",color=line.get_color(),lw=.65,alpha=.4)
                ax.set_yscale("log")
                ax.set_ylim(*limits[label,col])
                if col:
                    ax.set_xscale("log")
                    ax.set_xticks(S.executions,labels=S.executions)
                    ax.set_xlabel("Actions before replanning")
                else:
                    ax.set_xlabel("Context: past and current readings")
                    if row:
                        ax.axvline(REFERENCE,ls=":",color="#555555",lw=1)
                ax.set_title(("Direct action learner" if row==0 else "Theorem-compatible learner")+" · "+
                             ("one action per plan" if col==0 else f"fixed context {'n' if row==0 else REFERENCE}"),fontsize=11)
                ax.grid(axis="y",alpha=.22)
                if col==0:
                    ax.set_ylabel("Expert-tracking MSE")
        sine, scale = CASES[case]
        condition = "<" if scale==.59 else ">"
        fig.suptitle(f"{'Sine' if sine else 'Linear'} hard example · "
                     rf"$\Lambda_{{1/2}}(40,1) {condition} 1$", fontsize=14)
        axes[0,0].legend(fontsize=8,ncol=2)
        axes[1,1].legend(handles=[
            Line2D([],[],marker="o",ls="",color="#333",label="Certified"),
            Line2D([],[],marker="o",ls="",color="#333",mfc="white",label="Condition fails"),
        ],fontsize=8)
        core["save"](fig,OUT,case)


if __name__=="__main__":
    import sys
    OUT.mkdir(parents=True,exist_ok=True)
    if "--plot-only" in sys.argv:
        with (OUT/"metrics.csv").open() as f:
            rows=list(csv.DictReader(f))
    else:
        rows=run()
    plots(rows)
    print(f"{len(rows)} settings",flush=True)
