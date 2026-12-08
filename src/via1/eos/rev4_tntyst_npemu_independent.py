"""Independent cross-check of the TNTYST npe-mu relaxation strength (rev4). Does not import
rev4_tntyst_npemu.py.  Reads the raw CompOSE T=0 table (eos.nb, eos.yq, eos.thermo) from VIA1_TNTYST_DIR/T0.

Hadronic part:  mu_n - mu_p = -mu_q (CompOSE: mu_p = mu_b + mu_q, mu_n = mu_b), independent of the leptons.
P_B(n, Y_p) = P_table(n, Y_q=Y_p) - P_e^ideal(n Y_p)     (T = 0 ideal electron gas, hbar c = 197.327 MeV fm).
npe-mu matter: P = P_B(n, Y_p) + P_e(n Y_e) + P_mu(n Y_mu),  Y_e = Y_p - Y_mu.
beta equilibrium (transparent): -mu_q = mu_e = mu_mu.
M_U = n dP/dn at fixed (Y_p, Y_mu);  M_R = n dP/dn along the equilibrium path (centred differences in ln n).
Output: results/eos_rev4_tntyst_npemu_independent.csv
"""
from __future__ import annotations

import os
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

from via1.provenance import save_csv

MN = 939.565
HC = 197.327
ME, MMU = 0.511, 105.658


def fermi(nl, m):
    """T=0 ideal Fermi gas (g=2): chemical potential and pressure [MeV, MeV fm^-3] at number density nl [fm^-3]."""
    if nl <= 0:
        return m, 0.0
    k = (3 * np.pi ** 2 * nl) ** (1 / 3) * HC
    E = np.hypot(k, m)
    # P = (1/(24 pi^2)) [ k E (2k^2 - 3m^2) + 3 m^4 ln((k+E)/m) ] / (hbar c)^3
    P = (k * E * (2 * k ** 2 - 3 * m ** 2) + 3 * m ** 4 * np.log((k + E) / m)) / (24 * np.pi ** 2 * HC ** 3)
    return E, P


def load(base):
    nb = np.loadtxt(os.path.join(base, "eos.nb"), skiprows=2)
    yq = np.loadtxt(os.path.join(base, "eos.yq"), skiprows=2)
    th = np.loadtxt(os.path.join(base, "eos.thermo"), skiprows=1)
    PB = np.full((len(nb), len(yq)), np.nan)
    D = np.full_like(PB, np.nan)
    for row in th:
        i, j = int(row[1]) - 1, int(row[2]) - 1
        PB[i, j] = row[3] * nb[i] - fermi(yq[j] * nb[i], ME)[1]
        D[i, j] = -row[6] * MN                       # mu_n - mu_p
    return nb, yq, PB, D


def run():
    nb, yq, PB, D = load(os.path.join(os.environ["VIA1_TNTYST_DIR"], "T0"))
    sel = (nb > 0.03) & (nb < 1.2)
    ln = np.log(nb[sel])
    Psp = RectBivariateSpline(ln, yq, PB[sel], kx=3, ky=3)
    Dsp = RectBivariateSpline(ln, yq, D[sel], kx=3, ky=3)

    def P(L, yp, ym):
        n = np.exp(L)
        return float(Psp(L, yp)[0, 0]) + fermi(n * (yp - ym), ME)[1] + fermi(n * ym, MMU)[1]

    def eq(L):
        n = np.exp(L)

        def ymu_of(yp):                      # mu_mu = mu_e with Y_e = yp - ymu
            f = lambda ym: fermi(n * ym, MMU)[0] - fermi(n * (yp - ym), ME)[0]
            if f(0.0) >= 0:
                return 0.0
            return brentq(f, 0.0, yp * (1 - 1e-12), xtol=1e-14)

        def g(yp):
            ym = ymu_of(yp)
            return float(Dsp(L, yp)[0, 0]) - fermi(n * (yp - ym), ME)[0]
        ys = np.linspace(0.011, 0.2, 300)
        v = [g(y) for y in ys]
        for a, b, fa, fb in zip(ys[:-1], ys[1:], v[:-1], v[1:]):
            if fa * fb <= 0:
                yp = brentq(g, a, b, xtol=1e-13)
                return yp, ymu_of(yp)
        return np.nan, np.nan

    rows = []
    for h in (0.01, 0.02, 0.04):
        for nsat in (0.15, 0.16):
            for x in (1.0, 1.5, 2.0, 2.5, 3.0):
                L = np.log(x * nsat)
                yp, ym = eq(L)
                MU = (P(L + h, yp, ym) - P(L - h, yp, ym)) / (2 * h)
                (ypp, ymp), (ypm, ymm) = eq(L + h), eq(L - h)
                MR = (P(L + h, ypp, ymp) - P(L - h, ypm, ymm)) / (2 * h)
                rows.append(dict(h=h, nsat=nsat, n_over_nsat=x, n=x * nsat, Yp=yp, Ymu=ym, Ye=yp - ym,
                                 M_U=MU, M_R=MR, dM=MU - MR, dM_over_MR=(MU - MR) / MR))
                print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    save_csv("eos_rev4_tntyst_npemu_independent.csv", rows, __file__,
             dict(spline="RectBivariate cubic in (ln n, Y_q)", hbar_c=HC, leptons="ideal T=0"))
    return rows


if __name__ == "__main__":
    run()
