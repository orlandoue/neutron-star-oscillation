"""Phase 6.1-6.2 (revised after round-1 review): audit of bulk-viscosity prescriptions in merger simulations.

Admissibility criterion (linear response, near equilibrium): in an MIS / Maxwell-Cattaneo code with
tau u.grad Pi + Pi = -zeta Theta *added on top of the equilibrium pressure*, the frozen sound speed is
c_inf^2 = c_0^2 + zeta/[tau (eps+P)] (Camelio et al. I, eq. 42), so consistency with the code's own EoS
requires zeta/tau_Pi = Delta M(n,T,Y) of THAT EoS, plus c_inf <= 1.  Codes that evolve the composition
explicitly already use the frozen pressure and must not add Pi (they satisfy the criterion by construction).

Comparisons made here (all at n = 2 n_sat with Chabanov & Rezzolla's n_sat = 0.15 fm^-3; 0.16 also given):
 1. C&R PRL (arXiv:2307.10464): zeta_hat is the resonant peak of zeta_AC = zeta/(1+w^2 tau^2) at 1 kHz,
    so Delta M_implied = 2 w zeta_hat.  Their zeta/tau equals Delta M of their OWN schematic composition model
    (k_e (Y_e - Y_eq)^2 with an imposed Y_eq), not of TNTYST (the dynamics EoS), whose Delta M we could not
    compute [NO VERIFICADO: TNTYST composition data not available here].  We compare with the range of
    microphysical Delta M of the nucleonic EoSs computed in Phase 3, using a CONSISTENT composition class
    (npe mu for the analytic EoSs; npe-only rows reported separately; SFHo-npe sits near a zero of A at 2 n_sat
    and is excluded from ratio ranges).
 2. C&R PRD (arXiv:2311.13027) eq. 31 limiter: when the viscous characteristic speed exceeds c_max it sets
    zeta/tau = h (c_max^2 - c_s^2), i.e. c_inf = c_max.  It is a CAP, active only where zeta/tau (set by
    tau = tau_h) exceeds that value.  In the BNS runs (zeta = 2e29-1e30, tau_h ~ 2.7e-7 s) the raw ratio is
    462-2312 MeV fm^-3, above the cap at 2 n_sat, so the cap is ACTIVE there.  We report the cap, the raw value and
    dt_crit = zeta / [1.1 h (c_max^2 - c_s^2)] (time step below which the cap binds with tau = 1.1 dt).
Output: results/sims_admissibility.csv
"""
from __future__ import annotations

import numpy as np

from via1.eos.tables import cold_table
from via1.provenance import save_csv

MEV_FM3 = 1.602176634e33     # dyn/cm^2 per MeV/fm^3
OMEGA_1KHZ = 2 * np.pi * 1e3
EOS_NPEMU = ["SLy4", "SLy4_L76", "SLy4_L106", "DD2", "FSU2", "NL3"]     # admissible, own code (npe mu)
EOS_NPE_TAB = ["SFHo_tab", "DD2_tab"]                                     # CompOSE, npe only
NEAR_ZERO = {"SFHo_tab"}                                                  # A ~ 0 near 2 n_sat (artefact)
CMAX = 0.99
ZETA_PRD_TOV = (9.42e25, 1.98e26, 8.20e26)   # g cm^-1 s^-1, isolated-TOV tests of C&R PRD
ZETA_PRD_BNS = (2e29, 5e29, 1e30)            # g cm^-1 s^-1, BNS merger runs (zeta_0 = 1e30, zeta_0/2, zeta_0/5)
TAU_H_BNS = 2.7e-7                           # s, tau_h ~ 2.7e-4 ms in the BNS runs (arXiv:2311.13027, Sec. III.3.1)
ZETA_HAT = (("low", 0.4e30), ("medium", 1.0e30), ("high (labelled unrealistic by C&R)", 2.4e30))


def micro_at(model, n, muons=True):
    t = cold_table(model, muons=muons) if not model.endswith("_tab") else cold_table(model)
    g = lambda k: float(np.interp(n, t["n"], t[k]))
    MR, MU = g("M_R"), g("M_U")
    return dict(MR=MR, MU=MU, dM=MU - MR, cR2=g("cR2"), h=g("eps") + g("P"))


def qloc(MR, dM):
    return 2 * np.sqrt(MR * (MR + dM)) / dM if dM > 0 else np.inf


def run():
    rows = []
    for nsat in (0.15, 0.16):
        n = 2 * nsat
        sets = [(m, "npemu", micro_at(m, n, True)) for m in EOS_NPEMU] + \
               [(m, "npe", micro_at(m, n, False)) for m in EOS_NPEMU if not m.startswith("SLy4_")] + \
               [(m, "npe(tab)", micro_at(m, n)) for m in EOS_NPE_TAB]
        for case, zh in ZETA_HAT:
            dM = 2 * OMEGA_1KHZ * zh / MEV_FM3
            for m, comp, d in sets:
                rows.append(dict(paper="Chabanov&Rezzolla PRL", case=case, nsat=nsat, eos_micro=m, composition=comp,
                                 dM_implied_MeVfm3=dM, dM_over_MR_implied=dM / d["MR"], dM_micro_MeVfm3=d["dM"],
                                 dM_over_MR_micro=d["dM"] / d["MR"], ratio_implied_to_micro=dM / d["dM"],
                                 Qloc_implied=qloc(d["MR"], dM), Qloc_micro=qloc(d["MR"], d["dM"]),
                                 near_zero_artefact=m in NEAR_ZERO, cap_MeVfm3=np.nan, dt_crit_s=np.nan))
        for m, comp, d in sets:
            cap = d["h"] * (CMAX**2 - d["cR2"])
            for z in ZETA_PRD_BNS:
                dtc = (z / MEV_FM3) / (1.1 * cap)     # s : time step below which the cap binds (tau = 1.1 dt)
                raw = (z / MEV_FM3) / TAU_H_BNS       # MeV fm^-3 : zeta/tau_h in the BNS runs before capping
                rows.append(dict(paper="Chabanov&Rezzolla PRD limiter", case=f"BNS zeta={z:.3g}, raw zeta/tau={raw:.0f}, cap active={raw > cap}",
                                 nsat=nsat, eos_micro=m,
                                 composition=comp, dM_implied_MeVfm3=cap, dM_over_MR_implied=cap / d["MR"],
                                 dM_micro_MeVfm3=d["dM"], dM_over_MR_micro=d["dM"] / d["MR"],
                                 ratio_implied_to_micro=cap / d["dM"], Qloc_implied=qloc(d["MR"], cap),
                                 Qloc_micro=qloc(d["MR"], d["dM"]), near_zero_artefact=m in NEAR_ZERO,
                                 cap_MeVfm3=cap, dt_crit_s=dtc))
    save_csv("sims_admissibility.csv", rows, __file__, dict(cmax=CMAX, f_kHz=1.0, zeta_PRD_BNS=ZETA_PRD_BNS, tau_h_BNS=TAU_H_BNS))
    return rows


def summary(rows, nsat=0.15):
    out = {}
    for paper in ("Chabanov&Rezzolla PRL", "Chabanov&Rezzolla PRD limiter"):
        for case in dict.fromkeys(r["case"] for r in rows if r["paper"] == paper):
            rs = [r for r in rows if r["paper"] == paper and r["case"] == case and r["nsat"] == nsat
                  and not r["near_zero_artefact"] and r["composition"] == "npemu"]
            a = np.array([[r["dM_over_MR_implied"], r["ratio_implied_to_micro"], r["Qloc_implied"],
                           r["dM_implied_MeVfm3"], r["dt_crit_s"]] for r in rs])
            out[(paper, case)] = a
            print(paper, case, "dM/MR %.3g-%.3g" % (a[:, 0].min(), a[:, 0].max()),
                  "ratio-to-micro %.3g-%.3g" % (a[:, 1].min(), a[:, 1].max()),
                  "Qloc %.3g-%.3g" % (a[:, 2].min(), a[:, 2].max()),
                  "dM %.3g-%.3g MeV/fm3" % (a[:, 3].min(), a[:, 3].max()),
                  "" if np.all(np.isnan(a[:, 4])) else "dt_crit %.2e-%.2e s" % (np.nanmin(a[:, 4]), np.nanmax(a[:, 4])))
    return out


if __name__ == "__main__":
    summary(run())
