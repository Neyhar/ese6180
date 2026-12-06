"""Generate the complete rollout appendix from the saved experiment cases."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = {
    "short_one": "Short, one action",
    "short_chunk": "Short, two actions",
    "long_one": "Longer, one action",
    "certified_one": "Certified",
    "expert": "Expert",
    "zero": "Zero action",
    "first_feasible_one": "First feasible",
}


def number(value):
    if not value:
        return "--"
    if float(value) == 0:
        return "0"
    mantissa, exponent = f"{float(value):.4e}".split("e")
    e = int(exponent)
    if -2 <= e <= 2:
        return f"{float(value):.5g}"
    return rf"\({mantissa}\times 10^{{{e}}}\)"


def table(caption, headings, columns, rows):
    heading = " & ".join(headings) + r"\\"
    return "\n".join([
        r"\begin{longtable}{" + columns + "}",
        r"\caption{" + caption + r"}\\",
        r"\toprule", heading, r"\midrule", r"\endfirsthead",
        r"\toprule", heading, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endlastfoot",
        *(" & ".join(row) + r"\\" for row in rows),
        r"\end{longtable}",
    ])


def main():
    with (HERE / "results" / "cases.csv").open() as handle:
        records = list(csv.DictReader(handle))
    identities = ["ID", "\\(n\\)", "Plant", "Sensor", "Setting", "\\(h\\)", "\\(\\ell\\)"]
    stability, tracking = [], []
    for i, row in enumerate(records, 1):
        prefix = [str(i), row["n"], "Sine" if row["nonlinear"] == "True" else "Linear",
                  "Wide" if row["sensor"] == "expanding" else "Scalar",
                  CASE[row["case"]], row["h"], row["ell"]]
        stability.append(prefix + [number(row[k]) for k in
                                   ("rate", "certificate_gain", "bound_ratio")])
        tracking.append([str(i)] + [number(row[k]) for k in
                        ("peak", "end", "tracking_mse", "warm_tracking_mse")])
    assert len(stability) == len(tracking) == len(records)
    (HERE / "result_tables.tex").write_text("\n".join([
        r"\begingroup\footnotesize\setlength{\tabcolsep}{3.5pt}",
        table("Every saved rollout setting and its stability diagnostics.",
              identities + ["Rate", "\\(\\Lambda\\)", "Error / bound"],
              "rrlllrrrrr", stability),
        table("Every saved rollout setting and its measured outcomes. IDs match the previous table.",
              ["ID", "Peak distance", "Distance at step 200", "Tracking MSE", "Warm-start tracking MSE"],
              "rrrrr", tracking),
        r"\endgroup",
    ]) + "\n")


if __name__ == "__main__":
    main()
