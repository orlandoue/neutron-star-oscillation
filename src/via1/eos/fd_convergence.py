"""Finite-difference convergence of Delta M (Schur), A^2/|B| and path-derivative checks.
    python -m via1.eos.fd_convergence  -> results/eos_fd_convergence.csv"""
import numpy as np
from .tables import get_matter
from .constants import N0
from ..provenance import save_csv

rows = []
cases = [("SLy4", "npemu", None, 0.0), ("SLy4", "npemu", None, 5.0), ("SLy4", "trapped", 0.2, 30.0),
         ("DD2", "npemu", None, 0.0), ("DD2", "npemu", None, 5.0), ("DD2", "trapped", 0.2, 30.0)]
for model, reg, YL, T in cases:
    m = get_matter(model, reg, YL)
    for r in (1.0, 2.0, 3.0):
        n = r * N0
        Y = m.equilibrium_T(n, T)
        ref = None
        for h in (1.6e-2, 8e-3, 4e-3, 2e-3, 1e-3, 5e-4):
            o = m.moduli(n, T, Y=Y, rel=h)
            rows.append(dict(model=model, regime=reg, YL=YL if YL else np.nan, T=T, n_n0=r, rel_step=h,
                             dM=o["dM"], dM_AB=o["dM_AB"], M_U=o["M_U"], M_R=o["M_R"],
                             rel_diff_AB=o["dM_AB"] / o["dM"] - 1))
        if model == "SLy4":
            p = m.moduli_path(n, T)
            rows.append(dict(model=model, regime=reg, YL=YL if YL else np.nan, T=T, n_n0=r, rel_step=-1,
                             dM=p["M_U"] - p["M_R"], dM_AB=np.nan, M_U=p["M_U"], M_R=p["M_R"], rel_diff_AB=np.nan))
        print(model, reg, T, r, flush=True)
save_csv("eos_fd_convergence.csv", rows, __file__, dict(note="rel_step=-1: explicit path derivative (h=2e-4)"))
