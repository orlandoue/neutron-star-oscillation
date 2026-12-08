"""Independent cross-check of the TNTYST relaxation strength (does not use compose.py or
rev3_tntyst_table.py).  Reads the raw CompOSE T=0 table (eos.nb, eos.yq, eos.thermo) from VIA1_TNTYST_DIR/T0.

CompOSE thermo columns: i_T i_nb i_Yq Q1..Q7 with Q1 = P/n_B [MeV], Q4 = mu_q/m_n, Q5 = mu_l/m_n.
Neutrino-transparent beta equilibrium with electrons: mu_l = 0 (see load()).
Y_eq(n) is found by root-finding of mu_l in Y_q (cubic spline in Y_q at each table density).
P(n, Y_q) is splined in ln n (cubic) at fixed Y_q; M_U = n dP/dn|_Yq, M_R = n dP(n, Y_eq(n))/dn.
Output: results/eos_rev3_tntyst_independent.csv
"""
from __future__ import annotations

import os
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq

from via1.provenance import save_csv

MN = 939.565


def load(base):
    nb = np.loadtxt(os.path.join(base, "eos.nb"), skiprows=2)
    yq = np.loadtxt(os.path.join(base, "eos.yq"), skiprows=2)
    th = np.loadtxt(os.path.join(base, "eos.thermo"), skiprows=1)
    P = np.full((len(nb), len(yq)), np.nan)
    G = np.full_like(P, np.nan)
    for row in th:
        i, j = int(row[1]) - 1, int(row[2]) - 1
        P[i, j] = row[3] * nb[i]                 # Q1 * n_B
        # CompOSE: mu_i = B_i mu_b + Q_i mu_q + L_i mu_l  =>  mu_e = -mu_q + mu_l, mu_p = mu_b + mu_q.
        # beta equilibrium with free-streaming neutrinos (mu_nu = mu_l = 0):  mu_n = mu_p + mu_e  <=>  mu_l = 0.
        G[i, j] = row[7] * MN                    # mu_l  [MeV]
    return nb, yq, P, G


def run():
    base = os.path.join(os.environ["VIA1_TNTYST_DIR"], "T0")
    nb, yq, P, G = load(base)
    ln = np.log(nb)
    sel = (nb > 0.03) & (nb < 1.2)
    ln_s, P_s, G_s = ln[sel], P[sel], G[sel]
    # spline P in (ln n, Y_q); arcsinh-free: P > 0 in this range
    Psp = RectBivariateSpline(ln_s, yq, P_s, kx=3, ky=3)
    Gsp = RectBivariateSpline(ln_s, yq, G_s, kx=3, ky=3)

    def yeq(lnn):
        f = lambda y: float(Gsp(lnn, y)[0, 0])
        ys = np.linspace(yq[0], 0.3, 400)
        v = [f(y) for y in ys]
        for a, b, fa, fb in zip(ys[:-1], ys[1:], v[:-1], v[1:]):
            if fa * fb <= 0:
                return brentq(f, a, b, xtol=1e-12)
        return np.nan

    rows = []
    h = 0.02
    for nsat in (0.15, 0.16):
        for x in (1.0, 1.5, 2.0, 2.5, 3.0):
            n = x * nsat
            L = np.log(n)
            y0 = yeq(L)
            MU = float(Psp(L, y0, dx=1)[0, 0])                                   # n dP/dn = dP/dln n
            Pp = float(Psp(L + h, yeq(L + h))[0, 0]); Pm = float(Psp(L - h, yeq(L - h))[0, 0])
            MR = (Pp - Pm) / (2 * h)
            dY = (yeq(L + h) - yeq(L - h)) / (2 * h)                        # n dY_eq/dn
            rows.append(dict(nsat=nsat, n_over_nsat=x, n=n, Yeq=y0, n_dYeq_dn=dY, M_U=MU, M_R=MR, dM=MU - MR,
                             dM_over_MR=(MU - MR) / MR))
            print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    save_csv("eos_rev3_tntyst_independent.csv", rows, __file__, dict(h_ln=h, spline="RectBivariate cubic"))
    return rows


if __name__ == "__main__":
    run()
