# ESE 6180 midterm project report

Revised to emphasize theory: three pages develop definitions, reconstruction, action recovery, noiseless execution equivalence, tracking-error bounds, and the completed chunk-stability proposition. The fourth page contains supporting simulations, the remaining theoretical objective, and references. Four pages total, including references. Authors: Nihar Ballamudi and Kyle Horton.

## Build

This version uses the unmodified `l4dc2026.cls` from `/Users/nball/ESE618/midterm-report/l4dc2026.cls`, with the codebase's course-report metadata settings. The template controls the page dimensions, font sizes, spacing, headers, and author layout. Both authors are included. No geometry or custom type-size overrides are used.

Compile from this directory with `tectonic -X compile main.tex --keep-logs`. Alternatively, run pdfLaTeX twice with the JMLR/PMLR package and standard dependencies installed. Tectonic downloads missing dependencies on its first build. T1 font encoding ensures the template's Times fonts render correctly under Tectonic. The finished report has four pages including references, with theory on the first three pages and supporting evidence on the fourth.

The compact results table is self-contained. Supplementary figures from the earlier draft remain in the bundle but are not used in this version. Regenerate those with `python3 make_figure.py` using NumPy and Matplotlib.

## Evidence and scope

The report combines the theory discussed in the project chat, the partner's history-based incremental stability proposition, and two existing simulation studies in `/Users/nball/ESE618`. No simulation sweep was rerun or changed for this report. Figures and aggregate statistics were regenerated from the saved results. Existing reports and code were left unchanged.

Frozen data:

- `data/observability_metrics.csv`: copied from `results/latest/metrics.csv`.
- `data/observability_config.json`: copied from `results/latest/sweep_config.json`.
- `data/pitfalls_metrics.csv`: copied from `pitfalls/results/aligned/framework_sweep.csv`.
- `data/pitfalls_config.json`: copied from `pitfalls/results/aligned/config.json`.

Implementation inspected: `model.py`, `long_experiment.py`, `run_experiment.py`, and `pitfalls/pitfalls.py`, together with the saved experiment configurations and prior theory/report material. The current main-sweep CSV includes boundary radii and per-step spectral rates, which were absent from the narrative of the older repository midterm draft. This report uses the current saved values.

The supplementary figure uses n=10, h=4 and contexts 3 and 4. Failed rollouts remain infinite; their cross symbols are placed at a categorical display height, not treated as finite measurements. The spectral curve is computed by the simulation code; its narrow shaded range is the range over three seeds, not a confidence interval.

Validation performed: recomputed the 19-of-20 comparison, checked every r=h spectral radius is below one, recomputed the numerical comparisons and original results tables, and ran all six tests in `tests/test_long_experiment.py` successfully. The final PDF was compiled twice and all four pages were visually inspected. The claims distinguish noiseless representability, assumed sufficient stability conditions, measured learned-controller stability, and future work.

The report is an editable academic draft. It makes no claims about individual division of labor or novelty of the elementary linear-control results. Its text and mathematical synthesis were prepared with AI assistance; apply any course-specific disclosure requirements before submission.
