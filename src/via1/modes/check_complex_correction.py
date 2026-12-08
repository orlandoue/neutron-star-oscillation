"""Uniform complex-frequency version of the radial mode bound.

For a Debye mixture evaluated at omega = omega_r (1 + i eps), eps = Im w/Re w >= 0, the bound
Im[z/(1+z)] <= 1/[2(sqrt(1+eps^2) - eps)]  (z = i w tau)  holds for all tau, hence
    Im(omega^2)/Re(omega^2) <= c(eps) * B_exact,   c(eps) = 1/(sqrt(1+eps^2) - eps),
with B_exact the first-order bound evaluated with the dissipative eigenfunction and Re(omega^2).
Since Q^-1 = 2 eps <= 2eps/(1-eps^2) = Im(omega^2)/Re(omega^2), this bounds Q^-1 rigorously.
(i) verifies the scalar inequality numerically on a dense (eps, x) grid;
(ii) checks Im(omega^2)/Re(omega^2) <= c(eps) B_exact on every radial row of the dissipative test
     (single Debye channel and two channels; omega_loc redshift factors make eps local-dependent:
     eps_loc = eps exactly, since omega_loc = e^{-nu/2} omega rescales both parts).
Output: results/modes_complex_correction.csv
"""
from __future__ import annotations

import csv
import glob
import numpy as np

from via1.provenance import save_csv, RESULTS


def c_of_eps(eps):
    return 1.0 / (np.sqrt(1 + eps**2) - eps)


def scalar_check():
    worst = 0.0
    for eps in np.linspace(0, 3, 301):
        x = np.geomspace(1e-4, 1e4, 20001)
        z = 1j * x * (1 + 1j * eps)
        v = np.max((z / (1 + z)).imag) * 2 * (np.sqrt(1 + eps**2) - eps)
        worst = max(worst, v)
    return worst


def run():
    worst_scalar = scalar_check()
    print("scalar sup ratio (must be <= 1):", worst_scalar)
    rows = []
    # rev7: the legacy modes_dissipative_test_f0.01_partial.csv duplicated _radial_f0.01 row by row; removed
    for p in sorted(glob.glob(str(RESULTS / "modes_dissipative_test_radial_f*.csv"))):
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            if r["mode"] != "radial" or r["B_exact"] in ("", "nan"):
                continue
            Q = float(r["Qinv"]); Qt = float(r["Qtilde_inv"]); Bex = float(r["B_exact"])
            eps = Q / 2
            rows.append(dict(f=float(r["f"]), channels=r["channels"], omega_tau=float(r["omega_tau"]),
                             eps=eps, Qtilde_over_Bexact=Qt / Bex, c_eps=c_of_eps(eps),
                             ratio_corrected=Qt / (c_of_eps(eps) * Bex)))
    save_csv("modes_complex_correction.csv", rows, __file__, dict(worst_scalar=worst_scalar))
    w = max(rows, key=lambda r: r["ratio_corrected"])
    print("max Qtilde/(c(eps) B_exact) =", w["ratio_corrected"], w)
    for f in sorted(set(r["f"] for r in rows)):
        rs = [r for r in rows if r["f"] == f]
        print(f, "max Qt/Bex = %.4f  max corrected = %.4f" % (max(r["Qtilde_over_Bexact"] for r in rs),
                                                             max(r["ratio_corrected"] for r in rs)))
    return rows


if __name__ == "__main__":
    run()
