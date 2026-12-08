"""microphysical inputs at finite temperature for the
C&R limiter audit (src/via1/sims/limiter_profile.py).

For each analytic EoS and each n in n/n_sat = 1..3 (n_sat = 0.15 fm^-3, C&R PRL value) we record
  * T = 0  : cold beta-equilibrium npe-mu (cold_table): e_c, p_c, M_R, Delta M
  * T = 10 : neutrino-transparent beta-equilibrium npe-mu at fixed T: eps, P, Delta M (isentropic moduli)
  * T = 30 : (a) transparent npe-mu at fixed T (thermodynamics only used for the thermal energy e_th, and
             Delta M reported as an upper reference) and (b) neutrino-trapped npe-nu_e, Y_L = 0.2, fixed T
             (Delta M physical at T = 30 MeV, where neutrinos are trapped).
The thermal energy density used for the hybrid (Gamma_th) EoS is e_th(n,T) = eps(n,T;transparent beta-eq)
- e_c(n): same baryon density, so it is rho*eps_th in the notation of C&R (rho = m_b n).
Output: results/sims_audit_microT.csv
"""
from __future__ import annotations

import numpy as np

from via1.eos.tables import cold_table, get_matter
from via1.provenance import save_csv

NSAT = 0.15
X = np.round(np.arange(1.0, 3.0001, 0.1), 3)          # n / n_sat
MODELS = ["SLy4", "SLy4_L106", "DD2", "FSU2", "NL3"]
YL_TRAP = 0.2


def run(models=MODELS):
    n = X * NSAT
    rows = []
    for m in models:
        t = cold_table(m, crust=False)
        g = lambda k: np.interp(n, t["n"], t[k])
        ec, pc, MRc, dMc = g("eps"), g("P"), g("M_R"), g("dM")
        tr = get_matter(m, "npemu")
        o10 = tr.moduli_grid(n, 10.0)
        o30 = tr.moduli_grid(n, 30.0)
        o30t = get_matter(m, "trapped", YL_TRAP).moduli_grid(n, 30.0)
        for i, x in enumerate(X):
            rows.append(dict(model=m, x=float(x), n=float(n[i]), e_c=ec[i], p_c=pc[i], MR_c=MRc[i], dM_T0=dMc[i],
                             eps_T10=o10[i]["eps"], P_T10=o10[i]["P"], MR_T10=o10[i]["M_R"], dM_T10=o10[i]["dM"],
                             eps_T30=o30[i]["eps"], P_T30=o30[i]["P"], MR_T30=o30[i]["M_R"], dM_T30_transp=o30[i]["dM"],
                             MR_T30_trap=o30t[i]["M_R"], dM_T30_trap=o30t[i]["dM"], eps_T30_trap=o30t[i]["eps"]))
            print(m, x, {k: round(float(v), 4) for k, v in rows[-1].items() if k not in ("model",)}, flush=True)
        save_csv("sims_audit_microT.csv", rows, __file__, dict(nsat=NSAT, T=[0, 10, 30], YL_trapped=YL_TRAP,
                                                               models=models))
    return rows


if __name__ == "__main__":
    run()
