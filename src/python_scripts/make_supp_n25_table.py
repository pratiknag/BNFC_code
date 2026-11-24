# Created by Pratik Nag, November 2026
"""
Table S5 of the supplement (sparse conditioning on 25 of the 100 observed locations), in the
layout of Table S2: all nine models; CRPS, energy score and MAE of the copula field from each
model's metrics.json (copula scale); PICP and MPIW of the 90% intervals at the 875 locations
that are not conditioned on, from predictions.npz. The log scores and fit times do not depend on
the conditioning set and are those of Table S2. The best value of each measure is in bold (PICP:
closest to 0.90). Run from the repository root after run_simulations.sh:

  python src/python_scripts/make_supp_n25_table.py   # -> results_n25/figures/summary_table_n25.tex
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_main_tables import SIMULATIONS, cell, interval_scores, se  # noqa: E402
from make_supp_sim_all_table import MODELS  # noqa: E402

ROWS = [("CRPS", "crps", 4, "min"), ("Energy score", "energy_score", 3, "min"),
        ("MAE", "mae", 4, "min"), ("PICP $90\\%$", "picp", 3, "p90"),
        ("MPIW $90\\%$", "mpiw", 3, "min")]
OUT = "results_n25/figures/summary_table_n25.tex"


def path(sc, m, f):
    if m in ("m1", "m2"):
        return f"results_M1_M2/simulations_n25/{sc}/{m}/{f}"
    return f"results_n25/{sc}/{m}/{f}"


def main():
    out = ["% Table S5 body: written by src/python_scripts/make_supp_n25_table.py",
           "\\begin{tabular}{lccccccccc}", "\\toprule",
           " & \\multicolumn{2}{c}{BNFC} & \\multicolumn{4}{c}{Common factor copula} & "
           "\\multicolumn{1}{c}{Scale mixture} & \\multicolumn{2}{c}{Varying loading} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-10}",
           "Measure & stat & nonstat & Exponential & Gamma & Pareto & Gamma mix. & Student-$t$ & "
           "{Gaussian} & {Gamma} \\\\",
           "\\midrule"]
    for i, (sc, title) in enumerate(SIMULATIONS):
        val = {}
        for m in MODELS:
            j = json.load(open(path(sc, m, "metrics.json")))
            assert j["n_cond"] == 25, (sc, m, j["n_cond"])
            for _, key, _, _ in ROWS[:3]:
                s = j["summary"]["copula"][key]
                val[m, key] = (s["mean"], s["se"])
            picp, mpiw = interval_scores(path(sc, m, "predictions.npz"))
            val[m, "picp"], val[m, "mpiw"] = (picp.mean(), se(picp)), (mpiw.mean(), se(mpiw))
        if i:
            out.append("\\midrule")
        out.append(f"\\multicolumn{{10}}{{l}}{{\\textbf{{{title}}}}} \\\\[2pt]")
        for label, key, d, rule in ROWS:
            v = [val[m, key][0] for m in MODELS]
            b = (int(np.argmin([abs(x - 0.9) for x in v])) if rule == "p90"
                 else int(np.argmin(v) if rule == "min" else np.argmax(v)))
            out.append(f"\\quad {label} & " + " & ".join(
                cell(*val[m, key], d, k == b) for k, m in enumerate(MODELS)) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
