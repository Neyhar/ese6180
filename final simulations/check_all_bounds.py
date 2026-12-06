"""Check pointwise pulse bounds for every plant, sensor, dimension and fitted seed."""
import csv
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
core = runpy.run_path(str(HERE / "run.py"))
np, plt = core["np"], core["plt"]
certificate, simulate, write, save = (core[key] for key in ("certificate", "simulate", "write", "save"))


def main():
    with (HERE / "results" / "fits.csv").open() as source:
        fits = list(csv.DictReader(source))
    rows = []
    for fit in fits:
        n = int(fit["n"])
        nonlinear = fit["nonlinear"] == "True"
        gain, pole, rho = (float(fit[k]) for k in ("gain", "pole", "rho"))
        for sensor, minimum in (("expanding", 2), ("scalar", n)):
            first_one = next(h for h in range(minimum, core["HM"]+1)
                             if certificate(h, 1, gain, rho)[0] < 1)
            first_chunk = next(ell for ell in range(1, core["EM"]+1)
                               if certificate(minimum, ell, gain, rho)[0] < 1)
            settings = dict.fromkeys(((first_one, 1), (minimum, first_chunk), (first_one+8, 1)))
            for h, ell in settings:
                lam, constant = certificate(h, ell, gain, rho)
                assert lam < 1 and constant is not None
                for start in ("zero", "warm"):
                    error, _ = simulate(n, nonlinear, sensor, h, ell, gain, pole, start)
                    bound = .02 * constant * np.sqrt(rho)**np.arange(len(error))
                    ratio = error / bound
                    worst = int(np.argmax(ratio))
                    rows.append(dict(n=n, nonlinear=nonlinear, seed=fit["seed"], sensor=sensor,
                                     start=start, h=h, ell=ell, certificate_gain=lam,
                                     max_ratio=ratio[worst], step_of_max=worst+1,
                                     violations=np.count_nonzero(~np.isfinite(ratio) | (ratio>1+1e-10)),
                                     steps=len(error)))
        if fit["seed"] == str(core["SETTINGS"].seeds[-1]):
            print(f"Finished n={n}, sine={nonlinear}", flush=True)
    write("all_bound_checks.csv", rows)
    assert not any(r["violations"] for r in rows)
    plot(rows)
    print(f"{len(rows)} rollouts, {sum(r['steps'] for r in rows)} pointwise checks, "
          f"maximum ratio {max(r['max_ratio'] for r in rows):.6f}", flush=True)


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True, layout="constrained")
    settings = (
        ("First certified one-action context", "o", "#2878b5"),
        ("Minimum context, certified chunk", "s", "#a44343"),
        ("Eight extra readings, one action", "^", "#268a64"),
    )
    for ax, sensor in zip(axes, ("expanding", "scalar")):
        selected = [r for r in rows if r["sensor"] == sensor]
        for j, n in enumerate(core["DIMENSIONS"]):
            group = [r for r in selected if int(r["n"]) == n]
            first_one = min(int(r["h"]) for r in group if int(r["ell"]) == 1)
            categories = (
                [r for r in group if int(r["ell"]) == 1 and int(r["h"]) == first_one],
                [r for r in group if int(r["ell"]) > 1],
                [r for r in group if int(r["ell"]) == 1 and int(r["h"]) > first_one],
            )
            for k, ((label, marker, color), points) in enumerate(zip(settings, categories)):
                values = [float(r["max_ratio"]) for r in points]
                ax.scatter(j+(k-1)*.19+np.linspace(-.04,.04,len(values)), values, marker=marker,
                           color=color, s=18, alpha=.65, label=label if j==0 else None)
        ax.axhline(1, color="#555555", ls="--", label="Error reaches bound")
        ax.set(title=f"{sensor.capitalize()} sensor", xlabel="Number of states",
               xticks=range(len(core["DIMENSIONS"])), xticklabels=core["DIMENSIONS"], yscale="log")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Largest measured error / theorem bound")
    axes[1].legend(fontsize=7, loc="center right")
    save(fig, HERE/"results", "all_bound_checks")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        with (HERE / "results" / "all_bound_checks.csv").open() as source:
            plot(list(csv.DictReader(source)))
    else:
        main()
