"""two small checks on the full-GR f-mode ceiling of Table IV.

(a) Hot Delta M.  Table IV uses the cold Delta M(r). For the star that sets the physical minimum (FSU2, 1.4 Msun,
cold background, equilibrium full-GR eigenfunction) the practical estimate B = R_E D/(2 w_R^2 K_fl) is re-evaluated
with:
  (a) cold Delta M (reproduces Table IV);
  (b) "hot" Delta M: max(T=0, T=10 MeV, T=30 MeV transparent) between 1 and 3 n_sat (results/sims_audit_microT.csv,
      the same profile as App. D), cold elsewhere;
  (c) a uniform Delta M/M_R = 0.77 everywhere, the largest total strength with heat exchange found in Sec. IV
      (results/eos_audit_trapped_summary.json, max_total_with_heat = 0.768).  This is an upper envelope, not a
      profile of any model.
The background star stays cold (only Delta M is changed).

(b) Rotation.  The frequency term of the rotational correction (rotation_fc.py, Doneva et al. 2013 fits) is
applied star by star: Q_min(rot) = Q_min / factor(star), co-rotating branch (the larger factor), at Omega/2pi =
0.5 and 1 kHz, stars beyond mass shedding excluded.  The eigenfunction term O(m Omega/omega_0) is NOT computed (it
needs the O(Omega) Coriolis-coupled polar-axial perturbation problem, not implemented in this code).
Output: results/modes_rev5_misc.json
"""
from __future__ import annotations

import csv
import json

import numpy as np

from via1.modes.core import MEVFM3_TO_KM2
from via1.modes.fullgr import FullGRPolar, find_fmode, secant
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nc_for_mass
from via1.modes.run_fullgr_dissipative import const_mod
from via1.provenance import save_json, RESULTS

NSAT = 0.15
HEAT_MAX = 0.768117480018603     # results/eos_audit_trapped_summary.json, trapped.max_total_with_heat


def hot_profile(t_model, n_r, dM_cold_MeV):
    rs = [r for r in csv.DictReader(l for l in open(RESULTS / "sims_audit_microT.csv") if not l.startswith("#"))
          if r["model"] == t_model]
    nn = np.array([float(r["n"]) for r in rs])
    mx = np.array([max(float(r["dM_T0"]), float(r["dM_T10"]), float(r["dM_T30_transp"])) for r in rs])
    hot = dM_cold_MeV.copy()
    inr = (n_r >= nn[0]) & (n_r <= nn[-1])
    hot[inr] = np.maximum(hot[inr], np.interp(n_r[inr], nn, mx))
    return hot, (float(nn[0]), float(nn[-1]))


def hot_fmode(model="FSU2", M=1.4):
    t, eos = load_eos(model)
    nc_max, _ = find_mmax(t, eos)
    st = star_nc(t, eos, nc_for_mass(t, eos, M, nc_max), 2001)
    p = FullGRPolar(st)
    bg = p.bg
    wR, _ = find_fmode(p, "R")
    ef = p.eigenfunction(wR, "R")
    I = p.mode_integrals(wR, ef, "R")
    d = 0.02
    w1, _ = secant(lambda x: p.ain(x, const_mod(bg.MR * (1 + 1j * d * (bg.MU - bg.MR) / bg.MR))),
                   wR, wR * (1 + 1e-5) + 1e-6j * wR)
    R_E = float((w1**2 - wR**2).imag / (d * I["D"] / I["Kfl"]))
    nd = ef["nodes"]
    r = ef["r"]
    wD = I["wD"]
    MR = bg.MR[nd]
    dM_cold = (bg.MU - bg.MR)[nd]
    n_r = np.interp(np.log(bg.P[nd] / MEVFM3_TO_KM2), np.log(t["P"]), t["n"])
    hot_MeV, rng = hot_profile(model, n_r, dM_cold / MEVFM3_TO_KM2)
    w2K = float((wR**2).real * I["Kfl"])
    B = lambda dM: R_E * 0.5 * np.trapezoid(wD * dM, r) / w2K
    out = dict(model=model, M_target=M, R_E=R_E, Fc_eff=R_E * float(I["Fc"]),
               Qmin_cold=1 / B(dM_cold), Qmin_hot_profile=1 / B(hot_MeV * MEVFM3_TO_KM2),
               Qmin_uniform_heat_max=1 / B(HEAT_MAX * MR), heat_max=HEAT_MAX, hot_range_fm3=rng,
               dM_over_MR_eff_cold=float(np.trapezoid(wD * dM_cold, r) / np.trapezoid(wD * MR, r)),
               dM_over_MR_eff_hot=float(np.trapezoid(wD * hot_MeV * MEVFM3_TO_KM2, r) / np.trapezoid(wD * MR, r)),
               max_dM_over_MR_hot_in_star=float(np.max(hot_MeV * MEVFM3_TO_KM2 / MR)))
    return out


def rotation():
    rot = json.load(open(RESULTS / "rotation_rev4_modes.json"))
    rows_rot = rot["data"]["rows"] if "data" in rot else rot["rows"]
    tab = [r for r in csv.DictReader(l for l in open(RESULTS / "fullgr_rev4_modes.csv") if not l.startswith("#"))
           if r["set"] == "physical"]
    Q = {(r["model"], r["crust"], round(float(r["M"]), 4)): 1 / float(r["B_GR_eff"]) for r in tab}
    out = {}
    for fr in (0.5, 1.0):
        best = None
        for d in rows_rot:
            if d["frot_kHz"] != fr or d["x"] > 1:
                continue
            q = Q[(d["model"], d["crust"], round(d["M"], 4))]
            f = d["Fc_factor_fit_co"]
            v = q / f
            if best is None or v < best[0]:
                best = (v, d["model"], d["crust"], d["M"], f, q)
        fmax = max(d["Fc_factor_fit_co"] for d in rows_rot if d["frot_kHz"] == fr and d["x"] <= 1)
        out[f"frot_{fr}"] = dict(Qmin_rot_freq_term_min=best[0], at=best[1:4], factor_there=best[4], Qmin_there=best[5],
                                 factor_max_any_star=fmax, Qmin_global_over_factor_max=min(Q.values()) / fmax)
    out["eigenfunction_term"] = "not computed (needs O(Omega) polar-axial coupled problem; not implemented)"
    return out


def main():
    res = dict(hot=hot_fmode("FSU2", 1.4), rotation=rotation())
    save_json("modes_rev5_misc.json", res, __file__, dict(model="FSU2", M=1.4, heat_max=HEAT_MAX))
    print(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    main()
