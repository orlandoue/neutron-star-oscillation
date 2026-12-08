"""dissipative full-GR l=2 f-mode for the stars that set Q_min of the physical set.

The audit of run_fullgr_dissipative.py tested the first-order estimate Q_min = 1/(R_E B_GR) of Table IV only on a
Gamma=2 polytrope and on the stress test SLy4_L106 (1.4 Msun). Here the same exact test is run on the star that sets
the minimum of the physical set (FSU2, 1.4 Msun) and on the 1.4 Msun star of every other physical EoS
(Q_min increases with mass in every row of Table IV, so 1.4 Msun is each EoS's minimum).

Method (identical to run_fullgr_dissipative.debye): one Debye channel with the star's own Delta M(r) = M_U - M_R,
omega*tau swept; continuation in s from the frozen root; viscous part isolated by subtracting the QNM of the
companion problem with the real modulus Re M_D:
    Qtilde^-1_visc = Im[w^2(M_D) - w^2(Re M_D)] / Re[w^2]
and compared with the first-order ceiling B_eff = R_E B_GR = 1/Q_min (Table IV).
Output: results/modes_rev5_fullgr_dissipative.csv
Usage: python -m via1.modes.rev5_fullgr_dissipative [MODEL ...]   (default: FSU2)
"""
from __future__ import annotations

import sys

import numpy as np

from via1.modes.core import freq_kHz
from via1.modes.fast import modulus_array
from via1.modes.fullgr import FullGRPolar, find_fmode, secant
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nc_for_mass
from via1.modes.run_fullgr_dissipative import const_mod, c_eps
from via1.provenance import save_csv

OMEGA_TAU = np.geomspace(0.1, 10, 13)


def star(model, M=1.4, npts=2001):
    t, eos = load_eos(model)
    nc_max, _ = find_mmax(t, eos)
    return star_nc(t, eos, nc_for_mass(t, eos, M, nc_max), npts)


def run_star(name, st, omega_tau=OMEGA_TAU, nstep=5):
    p = FullGRPolar(st)
    bg = p.bg
    wU, _ = find_fmode(p, "U")
    wR, _ = find_fmode(p, "R")
    efR = p.eigenfunction(wR, "R")
    IR = p.mode_integrals(wR, efR, "R")
    d = 0.02
    w1, _ = secant(lambda x: p.ain(x, const_mod(bg.MR * (1 + 1j * d * (bg.MU - bg.MR) / bg.MR))),
                   wR, wR * (1 + 1e-5) + 1e-6j * wR)
    R_E = (w1**2 - wR**2).imag / (d * IR["D"] / IR["Kfl"])
    rows = []
    for wt in omega_tau:
        tau = wt / wU.real
        deb = ("debye", [tau], [1.0])
        w = complex(wU)
        wre = complex(wU)
        for s in np.linspace(0, 1, nstep + 1)[1:]:
            def mD(b, ww, s=s):
                MU = modulus_array(b, "U", ww)
                return MU + s * (modulus_array(b, deb, ww) - MU)

            def mRe(b, ww, s=s):
                return np.real(mD(b, ww, s)) + 0j
            w, _ = secant(lambda x: p.ain(x, mD), w, w * (1 + 1e-5) + 1e-6j * abs(w))
            wre, _ = secant(lambda x: p.ain(x, mRe), wre, wre * (1 + 1e-5) + 1e-6j * abs(wre))
        res = abs(complex(p.residual(np.array([w]), deb)[0]))
        Qv = 2 * (w.imag - wre.imag) / w.real
        Qt = (w**2 - wre**2).imag / (w**2).real
        ef = p.eigenfunction(w, deb)
        nd = ef["nodes"]
        wD = np.exp((bg.lam + bg.nu)[nd] / 2) * np.abs(ef["theta"]) ** 2 * ef["r"] ** 2
        Kfl = p.mode_integrals(w, ef, deb)["Kfl"]
        Dd = np.trapezoid(wD * (bg.MU - bg.MR)[nd], ef["r"])
        B_ex = c_eps(Qv / 2) * 0.5 * Dd / ((w**2).real * Kfl)
        row = dict(star=name, M=st.M if hasattr(st, "M") else np.nan, omega_tau=wt, f_kHz=freq_kHz(w.real),
                   Qinv_visc=Qv, Qtilde_visc=Qt, B_GR=IR["B"], R_E=R_E, B_GR_eff=R_E * IR["B"],
                   Qmin_first_order=1 / (R_E * IR["B"]), B_exact_eff=R_E * B_ex,
                   ratio_Beff=Qt / (R_E * IR["B"]), ratio_Bex_eff=Qt / (R_E * B_ex),
                   Q_measured=1 / Qt if Qt > 0 else np.inf, residual=res, Fc_GR=IR["Fc"])
        rows.append(row)
        print({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return rows


def main(models):
    rows = []
    for m in models:
        rows += run_star(f"{m}_1.4", star(m))
        save_csv(f"modes_rev5_fullgr_dissipative_{'_'.join(models)}.csv", rows, __file__,
                 dict(models=models, M=1.4, omega_tau=list(OMEGA_TAU), nstep=5, npts=2001))
    return rows


if __name__ == "__main__":
    main(sys.argv[1:] or ["FSU2"])
