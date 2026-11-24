#!/usr/bin/env python
# Created by Pratik Nag, November 2026
"""
Section S7 and Table S9 of the supplement: approximate variances d_i = diag{(U U')^{-1}} of the Vecchia
approximation and the error of the Gaussian log-density against the exact one,
with and without renormalization to D^{-1}(U U')^{-1}D^{-1}, for the 32 x 32
ERA5 grid and the correlation function, range and nugget of a fitted BNFC model
(--params; squared exponential or exponential).
The mean of (approx - exact) log-density over draws from the exact N(0, Sigma)
estimates -KL{N(0,Sigma) || approx}; the error is reported per location.
"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import VecchiaFactor

p = argparse.ArgumentParser()
p.add_argument("--coords", default="application_precipitation_v2/sample_copula_full-10591.csv")
p.add_argument("--params", default="application_precipitation_full/models/posterior_params_nonstat.pth")
p.add_argument("--m", type=int, nargs="+", default=[10, 20, 30])
p.add_argument("--draws", type=int, default=1000)
p.add_argument("--out", default="results_application_full/benchmark/vecchia_renorm_check.csv")
a = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
c = pd.read_csv(a.coords)[["x1", "x2"]].values
par = torch.load(a.params, map_location="cpu")
ls, tau = float(par["lengthscale"]), float(par["nugget"])
kern = par.get("kernel", "se")
D = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
R = np.exp(-D / ls) if kern == "exponential" else np.exp(-0.5 * D ** 2 / ls ** 2)
S = torch.tensor((1 - tau) * R + tau * np.eye(len(c)), device=dev)
L = torch.linalg.cholesky(S)
w = (L @ torch.tensor(np.random.default_rng(123).standard_normal((len(c), a.draws)), device=dev)).T
lp_ex = -0.5 * (torch.linalg.solve_triangular(L, w.T, upper=False) ** 2).sum(0) \
        - torch.log(torch.diagonal(L)).sum()
rows = []
for m in a.m:
    row = {"kernel": kern, "n": len(c), "m": m, "lengthscale": ls, "nugget": tau}
    for ren in (False, True):
        vf = VecchiaFactor(c, m, dev, renormalize=ren)
        U = vf.factor(kern, ls, tau)
        q, ld = vf.quad_logdet(w, U)
        diff = ((-0.5 * q - 0.5 * ld) - lp_ex) / len(c)
        key = "renorm" if ren else "plain"
        row[f"err_{key}"], row[f"se_{key}"] = diff.mean().item(), (diff.std() / np.sqrt(a.draws)).item()
        if not ren:
            d = vf.variances(U).cpu().numpy()
            row.update(d_min=d.min(), d_max=d.max(), mean_abs_d_minus_1=np.abs(d - 1).mean())
    rows.append(row); print(row)
pd.DataFrame(rows).to_csv(a.out, index=False); print("wrote", a.out)
