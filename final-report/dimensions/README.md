# ESE 6180 state-dimension report

Build `main.tex` with the JMLR class and its dependencies available to TeX.

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The local Tectonic cache can supply the JMLR class for pdfLaTeX. See the build
instructions one level up. The report includes the original five-dimension
sweep and the targeted pulse study. From the repository root, regenerate both
sets of results and refresh the three figures used by this report:

```sh
python3 -B observability2/dimensions/run.py
python3 -B -m observability2.dimensions.pulse_study
cp final-report/pulse-study/{history,tightness,pulse_size}.pdf final-report/dimensions/figures/
```

The LaTeX source bundle includes all figures referenced by the report.

Reproduce the fixed scalar-sensor reconstruction audit and its CSV with:

```sh
python3 -B -m observability2.dimensions.scalar_sensor
```

Run the matched closed-loop comparison of both sensors from the repository root
with `python3 -B -m observability2.dimensions.sensor_comparison`. It uses mpmath
for the 60-digit dynamics and regenerates the sensor comparison figure.

From the repository root, regenerate the Pitfalls-style learner run and figures:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -m observability2.dimensions.learner
python3 -B -m observability2.dimensions.learner_figures
```

Run the theorem check for the fitted reconstruction-and-simulator controller:

```sh
python3 -B -m observability2.dimensions.learner_certificate
```
