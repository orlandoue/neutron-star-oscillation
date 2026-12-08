"""crust--core consistency of the tabulated (CompOSE) cold EoSs.

The survey tables (`via1.eos.tables.cold_table`) glue the Read et al. (2009) SLy piecewise-polytrope crust
to every core at the crossing of P_core(n) and P_crust(n) in 0.03 <= n <= 0.10 fm^-3 (crust.glue).  For the
CompOSE tables SFHo_tab = SFH(SFHo) and DD2_tab = HS(DD2) this discards the model's own inhomogeneous
(nuclei + nucleons, NSE) matter between n = 0.025 fm^-3 (first cached point) and the glue density
(0.045-0.051 fm^-3), and replaces it by the SLy crust.

`unified_cold_table(model)` keeps every cached point of the CompOSE model (n >= N_CORE = 0.025 fm^-3,
rho >= 4.2e13 g cm^-3, inner crust) and uses the Read SLy crust only for n <= N_BRIDGE = 0.0125 fm^-3.
In between, a thermodynamically consistent bridge: ln P linear in ln n (P and n continuous at both ends),
eps from the first law d eps/dn = (eps + P)/n starting from the crust value, M_U = M_R = n dP/dn
(Delta M = 0, as in the crust).  The residual eps mismatch at n = N_CORE is reported (junction_eps_jump).
A pressure-continuous junction at N_CORE without bridge was tried first and rejected: at that pressure the
SLy crust has n = 0.0206 fm^-3 (DD2), i.e. a 17% density discontinuity that creates a spurious interface
mode in the Cowling problem.
Below N_BRIDGE the crust is still SLy: the raw CompOSE files (150-175 MB) are not in the repository and
VIA1_COMPOSE_DIR is not set, so the table cannot be extended to lower density offline.  The survey
(run_rev4_fullgr_table.py) reports the mass fraction and the share of the compression integral below
N_CORE, which bounds the residual glue effect.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from via1.eos.crust import crust_of_rho, K as KCR, GAM as GCR, M_U_MEV
from via1.eos.constants import MEV_FM3_TO_G_CM3
from via1.eos.tables import cold_table, TABULATED
from via1.modes.core import TabulatedEoS

N_BRIDGE = 0.0125
N_BRIDGE_PTS = 16
TO_RHO = MEV_FM3_TO_G_CM3 * M_U_MEV


def unified_cold_table(model, P_surf=1e-12, npts=80, n_bridge=N_BRIDGE):
    """CompOSE core table down to n = 0.025 fm^-3 + consistent bridge + Read crust below 0.0125 fm^-3."""
    if model not in TABULATED:
        raise ValueError(f"{model}: unified variant only defined for {TABULATED}")
    core = cold_table(model, crust=False)
    n1, P1 = float(core["n"][0]), float(core["P"][0])
    b0 = crust_of_rho(np.array([n_bridge * TO_RHO]))
    n0, P0, e0 = float(b0["n"][0]), float(b0["P"][0]), float(b0["eps"][0])
    slope = np.log(P1 / P0) / np.log(n1 / n0)
    Pb = lambda n: P0 * (n / n0) ** slope
    nb = np.geomspace(n0, n1, N_BRIDGE_PTS + 1)
    sol = solve_ivp(lambda n, e: (e + Pb(n)) / n, (n0, n1), [e0], t_eval=nb, rtol=1e-12, atol=1e-14)
    eb = sol.y[0]
    rho_bot = (P_surf * MEV_FM3_TO_G_CM3 / KCR[0]) ** (1 / GCR[0])
    rho = np.geomspace(rho_bot, n_bridge * TO_RHO, npts)[:-1]
    c = crust_of_rho(rho)
    nbr = nb[:-1]
    Mbr = slope * Pb(nbr)
    nc, nbn = len(rho), len(nbr)
    out = {}
    out["n"] = np.concatenate([c["n"], nbr, core["n"]])
    out["P"] = np.concatenate([c["P"], Pb(nbr), core["P"]])
    out["eps"] = np.concatenate([c["eps"], eb[:-1], core["eps"]])
    for k in ("M_U", "M_R"):
        out[k] = np.concatenate([c["M"], Mbr, core[k]])
    out["dM"] = np.concatenate([np.zeros(nc + nbn), core["M_U"] - core["M_R"]])
    out["region"] = np.concatenate([np.zeros(nc, int), np.full(nbn, 2, int), np.ones(len(core["n"]), int)])
    out["bridge_slope_Gamma"] = float(slope)
    out["junction_n_core"] = n1
    out["junction_eps_jump"] = float(core["eps"][0] - eb[-1])
    out["junction_eps_jump_rel"] = float(core["eps"][0] / eb[-1] - 1)
    out["model"] = model + "_unified"
    out["regime"] = "npe"
    # guard positivity of the cached CompOSE moduli for the log interpolation (table-resolution noise)
    for k in ("M_U", "M_R"):
        out[k] = np.maximum(out[k], 1e-6 * np.max(out[k]))
    return out


def load_unified(model, n_bridge=N_BRIDGE):
    t = unified_cold_table(model, n_bridge=n_bridge)
    eos = TabulatedEoS.from_MeVfm3(t["P"], t["eps"], t["M_U"], t["M_R"], name=t["model"],
                                   P_surf=t["P"][0] * 1.0001)
    return t, eos
