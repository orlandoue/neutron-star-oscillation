"""linearised two-channel Urca kinetics around the transparent finite-T steady state
(npe mu, separate electron and muon Urca balances, as in urca.mu_delta_npemu) -- is the rate matrix symmetric?

Kinetics (urca.py rates; dU full phase space, mU Fermi-surface approximation):
    n dY_e/dt  = R_e  = [Gamma_nd^e - Gamma_ec^e](dU + mU)
    n dY_mu/dt = R_mu = [Gamma_nd^mu - Gamma_ec^mu](dU + mU)
at fixed (n, T), as functions of the affinities d = (dmu_e, dmu_mu) = (mu_n-mu_p-mu_e, mu_n-mu_p-mu_mu); the
composition is Y(d) (urca.Y_at_dmu2).  Steady state: R(d*) = 0, d* = (mu_Delta^e, mu_Delta^mu).
Linearisation: R = K (d - d*),  K_ij = dR_i/dd_j (central differences, steps eps T, eps = 0.05 and 0.1).
Onsager reciprocity would mean K symmetric (the kinetic coefficients multiplying the conjugate forces).
Reported: K, asym = |K_emu - K_mue| / sqrt(K_ee K_mumu), offdiag = max|K_ij| / sqrt(K_ee K_mumu) (i != j).
Output: results/eos_rev4_micro_onsager.csv
"""
from __future__ import annotations
import sys
import numpy as np
from .tables import get_matter
from .urca import mu_delta_npemu, Y_at_dmu2, rates_npemu
from ..provenance import save_csv

N0 = 0.16
POINTS = [("DD2", 2.0, 5.0), ("DD2", 2.0, 10.0), ("SLy4", 3.0, 10.0), ("SLy4", 1.0, 5.0)]
EPS = (0.05, 0.1)


def R_of(m, n, T, d, Y0):
    Y = Y_at_dmu2(m, n, T, np.asarray(d, float), Y0)
    r = rates_npemu(m, n, T, Y)
    return np.array([r["dU_nd_e"] + r["mU_nd_e"] - r["dU_ec_e"] - r["mU_ec_e"],
                     r["dU_nd_mu"] + r["mU_nd_mu"] - r["dU_ec_mu"] - r["mU_ec_mu"]]), Y


def run(points=POINTS):
    rows = []
    for model, x, T in points:
        m = get_matter(model, "npemu")
        n = x * N0
        dstar, info = mu_delta_npemu(m, n, T, return_info=True)
        Y0 = info["Y"]
        R0, _ = R_of(m, n, T, dstar, Y0)
        for eps in EPS:
            K = np.zeros((2, 2))
            for j in range(2):
                e = np.zeros(2); e[j] = eps * T
                Rp, _ = R_of(m, n, T, dstar + e, Y0); Rm, _ = R_of(m, n, T, dstar - e, Y0)
                K[:, j] = (Rp - Rm) / (2 * eps * T)
            sc = np.sqrt(abs(K[0, 0] * K[1, 1]))
            r = dict(model=model, n_n0=x, T=T, muD_e=float(dstar[0]), muD_mu=float(dstar[1]), Ye=float(Y0[0]),
                     Ymu=float(Y0[1]), eps=eps, R0_e=float(R0[0]), R0_mu=float(R0[1]),
                     K_ee=K[0, 0], K_emu=K[0, 1], K_mue=K[1, 0], K_mumu=K[1, 1],
                     offdiag=float(max(abs(K[0, 1]), abs(K[1, 0])) / sc), asym=float(abs(K[0, 1] - K[1, 0]) / sc))
            rows.append(r)
            print({k: (float(f"{v:.5g}") if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    save_csv("eos_rev4_micro_onsager.csv", rows, __file__, dict(points=points, eps=EPS, N0=N0))
    return rows


if __name__ == "__main__":
    run()
