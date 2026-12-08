"""Zero of Delta M in neutrino-trapped matter (Alford, Harutyunyan & Sedrakian, PRD 100, 103021 (2019),
arXiv:1907.04192): the susceptibility A = n d(dmu)/dn|_Y vanishes where the beta-equilibrium proton fraction
is stationary in density. Scan n at fixed (Y_L, T); report sign changes of A (isentropic: fixed s/n and Y;
isothermal: fixed T and Y, as used by AHS 2019).

    python -m via1.eos.zero_scan <model>   ->  results/eos_trapped_zero_<model>.csv, eos_trapped_scan_<model>.csv
"""
from __future__ import annotations
import sys
import numpy as np
from .tables import get_matter
from .constants import N0
from ..provenance import save_csv

YLS = [0.1, 0.2, 0.3, 0.4]
TS = [10.0, 20.0, 30.0, 40.0, 50.0]
NGRID = N0 * np.linspace(0.3, 3.0, 28)


def run(model):
    rows, zeros = [], []
    for YL in YLS:
        m = get_matter(model, "trapped", YL)
        for T in TS:
            A, AT, Ye = [], [], []
            for n in NGRID:
                o = m.moduli(float(n), T)
                A.append(o["A"][0]); AT.append(o["A_T"][0]); Ye.append(o["Y"][0])
                rows.append(dict(model=model, YL=YL, T=T, n=n, n_n0=n / N0, Ye=o["Y"][0], Ynu=o["Ynu"],
                                 A=o["A"][0], A_T=o["A_T"][0], dM=o["dM"], dM_T=o["dM_T"],
                                 dM_over_MR=o["dM"] / o["M_R"], dMT_over_MRT=o["dM_T"] / o["M_R_T"]))
            for lab, arr in (("isentropic", np.array(A)), ("isothermal", np.array(AT))):
                idx = np.where(np.sign(arr[:-1]) != np.sign(arr[1:]))[0]
                for i in idx:
                    w = arr[i] / (arr[i] - arr[i + 1])
                    nz = NGRID[i] + w * (NGRID[i + 1] - NGRID[i])
                    zeros.append(dict(model=model, YL=YL, T=T, definition=lab, n_zero=nz, n_zero_n0=nz / N0))
            print(model, YL, T, flush=True)
    p = dict(model=model, YLS=YLS, TS=TS, ngrid_n0=list(NGRID / N0))
    save_csv(f"eos_trapped_scan_{model}.csv", rows, __file__, p)
    save_csv(f"eos_trapped_zero_{model}.csv", zeros or [dict(model=model, YL=np.nan, T=np.nan,
                                                              definition="none", n_zero=np.nan, n_zero_n0=np.nan)],
             __file__, p)


if __name__ == "__main__":
    run(sys.argv[1])
