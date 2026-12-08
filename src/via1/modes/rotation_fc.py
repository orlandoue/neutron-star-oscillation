"""order-of-magnitude rotational correction to the compressional fraction F_c of the
l=|m|=2 f-mode.

Argument (derived here, slow rotation, uniform Omega; see mode_bound_GR.tex):
  * F_c = Y/(omega_c^2 K), Y = int e^{(lam+nu)/2} M_R theta^2 r^2 dr, K the kinetic integral;
    delta F_c/F_c = delta Y/Y - delta K/K - 2 delta omega_c/omega_0;
  * at O(Omega) the Coriolis force couples the polar l=2 mode to axial (toroidal) l=1,3 components, which are
    divergence-free (no compression; they enter K only at O(Omega^2)), and corrects the polar l=2 part itself by a
    relative amount O(m Omega/omega_0) with a coefficient NOT computed here;
  * the frequency term is taken from the verified fits below:  omega_c = omega_0 (1 + a1 x + a2 x^2), x = Omega/Omega_K.
    We report (omega_0/omega_c)^2 (fit) and its first-order part 1 - 2 a1 x.  This is the frequency contribution only;
    the eigenfunction contribution is of the same order, O(Omega/omega_0), with unknown coefficient.
Inputs (verified in arXiv:1305.7197, Doneva, Gaertig, Kokkotas & Krueger, PRD 88, 044052 (2013); Cowling
approximation, uniformly rotating realistic-EoS stars, comoving frame):
  Eq. (21) l=m=2 (counter-rotating, potentially unstable) branch:  omega_c/omega_0 = 1 + 0.402 x - 0.406 x^2
  Eq. (24) stable (co-rotating, prograde) branch:                  omega_c/omega_0 = 1 - 0.235 x - 0.358 x^2
  Eq. (29) Kepler frequency: Omega_K/2pi [kHz] = 1.716 sqrt(Mbar/Rbar^3) - 0.189, Mbar = M/1.4 Msun, Rbar = R/10 km
    (non-rotating M, R).
Remnant-like rotation: Omega/2pi = 0.5 and 1.0 kHz (core and maximum of the rotation laws of App. D).
Applied to the physical-set stars of Table III (results/fullgr_rev4_modes.csv).
Output: results/rotation_rev4_modes.json
"""
from __future__ import annotations

import csv

import numpy as np

from via1.provenance import RESULTS, save_json

A_U = (0.402, -0.406)
A_S = (-0.235, -0.358)
FROT_KHZ = (0.5, 1.0)


def fK_kHz(M, R):
    return 1.716 * np.sqrt((M / 1.4) / (R / 10.0) ** 3) - 0.189


def ratio(a, x):
    return 1 + a[0] * x + a[1] * x**2


def main():
    with open(RESULTS / "fullgr_rev4_modes.csv") as fh:
        rows = [r for r in csv.DictReader(l for l in fh if not l.startswith("#")) if r["set"] == "physical"]
    out = []
    for r in rows:
        M, R, f0 = float(r["M"]), float(r["R_km"]), float(r["f_GR_R"])
        fK = fK_kHz(M, R)
        for fr in FROT_KHZ:
            x = fr / fK
            d = dict(model=r["model"], crust=r["crust"], M=M, R_km=R, f0_kHz=f0, fK_kHz=fK, frot_kHz=fr, x=x,
                     Omega_over_omega0=fr / f0)
            for lab, a in (("counter", A_U), ("co", A_S)):
                wc = ratio(a, x) if x <= 1 else np.nan
                d[f"Fc_factor_first_order_{lab}"] = 1 - 2 * a[0] * x
                d[f"Fc_factor_fit_{lab}"] = wc**-2 if x <= 1 else np.nan
            out.append(d)
    xs = np.array([d["x"] for d in out])
    summ = {}
    for fr in FROT_KHZ:
        s = [d for d in out if d["frot_kHz"] == fr]
        ok = [d for d in s if d["x"] <= 1]
        summ[f"frot_{fr}"] = dict(
            x_range=[min(d["x"] for d in s), max(d["x"] for d in s)],
            Omega_over_omega0_range=[min(d["Omega_over_omega0"] for d in s), max(d["Omega_over_omega0"] for d in s)],
            n_beyond_Kepler=len(s) - len(ok),
            first_order_co=[min(d["Fc_factor_first_order_co"] for d in s), max(d["Fc_factor_first_order_co"] for d in s)],
            first_order_counter=[min(d["Fc_factor_first_order_counter"] for d in s),
                                 max(d["Fc_factor_first_order_counter"] for d in s)],
            fit_co=[min(d["Fc_factor_fit_co"] for d in ok), max(d["Fc_factor_fit_co"] for d in ok)] if ok else None,
            fit_counter=[min(d["Fc_factor_fit_counter"] for d in ok), max(d["Fc_factor_fit_counter"] for d in ok)] if ok else None)
    summ["fK_kHz_range"] = [min(d["fK_kHz"] for d in out), max(d["fK_kHz"] for d in out)]
    save_json("rotation_rev4_modes.json", dict(summary=summ, rows=out), __file__,
              dict(fits="Doneva et al. 2013 Eqs. (21), (24), (29)", frot_kHz=FROT_KHZ))
    print(summ)
    return summ


if __name__ == "__main__":
    main()
