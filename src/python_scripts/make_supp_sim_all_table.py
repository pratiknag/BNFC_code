# Created by Pratik Nag, November 2026
"""
Body of Table S2 of the supplement (simulation study, all models), from the saved outputs, with
the same sources and conventions as make_main_tables.py:

  CRPS, energy score, MAE, log scores: results_M1_M2/simulations/<scenario>/comparison.csv
  PICP and MPIW of the 90% intervals at the 800 unobserved locations: predictions.npz
  fit times: simulations_*/models/*.json (BNFC: fit + pSGLD weight samples; asterisk: estimated)

The best value of each measure is in bold (PICP: closest to 0.90). Run from the repository root
after run_simulations.sh:

  python src/python_scripts/make_supp_sim_all_table.py   # -> results/supp_sim_all_rows.tex
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_main_tables import ROWS, SIMULATIONS, cell, fit_time, interval_scores, se  # noqa: E402

MODELS = ["stat", "nonstat", "exponential", "gamma", "pareto", "mixgamma", "tcopula", "m1", "m2"]
OUT = "results/supp_sim_all_rows.tex"


def prediction_path(sc, m):
    if m in ("m1", "m2"):
        return f"results_M1_M2/simulations/{sc}/{m}/predictions.npz"
    return f"results/{sc}/{m}/predictions.npz"


def main():
    out = ["% Table S2 body: written by src/python_scripts/make_supp_sim_all_table.py"]
    for i, (sc, title) in enumerate(SIMULATIONS):
        c = pd.read_csv(f"results_M1_M2/simulations/{sc}/comparison.csv")
        val = {}
        for m in MODELS:
            for _, key, _, _ in ROWS[:5]:
                r = c[(c.measure == key) & (c.model == m)].iloc[0]
                val[m, key] = (r["mean"], r["se"])
            picp, mpiw = interval_scores(prediction_path(sc, m))
            val[m, "picp"], val[m, "mpiw"] = (picp.mean(), se(picp)), (mpiw.mean(), se(mpiw))
        if i:
            out.append("\\midrule")
        out.append(f"\\multicolumn{{10}}{{l}}{{\\textbf{{{title}}}}} \\\\[2pt]")
        for label, key, d, rule in ROWS:
            v = [val[m, key][0] for m in MODELS]
            b = (int(np.argmin([abs(x - 0.9) for x in v])) if rule == "p90"
                 else int(np.argmin(v) if rule == "min" else np.argmax(v)))
            out.append(f"\\quad {label} & " + " & ".join(
                cell(*val[m, key], d, j == b) for j, m in enumerate(MODELS)) + " \\\\")
        times = []
        for m in MODELS:
            t, est = fit_time(f"{sc}/models", m)
            times.append(f"${t:.0f}$" + ("$^{*}$" if est else ""))
        out.append("\\quad Fit time (s) & " + " & ".join(times) + " \\\\")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
