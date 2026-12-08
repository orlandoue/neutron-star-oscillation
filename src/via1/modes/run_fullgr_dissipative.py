"""energy normalisation and the dissipative full-GR f-mode.

Part "weights": is the GR dissipation weight right, and what normalises it?
  For an imaginary modulus perturbation delta M = i d M_R g_k(r) localised by Gaussian bumps g_k
  (centres r/R = 0.15 ... 0.95), the exact first-order shift Im[w^2(d) - w^2(0)] of the full-GR QNM is
  compared with  d int e^{(lam+nu)/2} M_R g_k |theta|^2 r^2 dr / K_fl  (fluid kinetic energy at infinity).
  If the weight e^{(lam+nu)/2} |theta|^2 r^2 (proper volume x redshift x local dissipation) is right,
  the ratio R_k is the same for every bump, and R_E = <R_k> fixes the exact normaliser
  N = K_fl / R_E.  A bump-dependent R_k would expose a wrong weight.
Part "debye": complex Debye modulus, one channel, omega tau swept, continuation in s from the frozen
  root (M_s = M_U + s (M_D - M_U)).  The viscous part of the damping is isolated by subtracting the
  QNM of the companion problem with the real modulus Re M_D (same GW coupling to first order):
      Q^-1_visc = 2 [Im w(M_D) - Im w(Re M_D)] / Re w.
  Compared with: B_GR (equilibrium eigenfunction, K_fl), R_E B_GR, and the dissipative-eigenfunction
  form c(eps) (1/2) int e^{(lam+nu)/2} dM |theta|^2 r^2 / (Re w^2 K_fl) times R_E.
Stars: Gamma=2 K=100 polytrope (M=1.40) with constant dM/M_R = 0.3, and SLy4_L106 at 1.4 Msun
(realistic profile; Delta M = 0 in the crust).
Output: results/modes_audit_fullgr_weights.csv, results/modes_audit_fullgr_dissipative.csv
"""
from __future__ import annotations

import sys
import numpy as np

from via1.modes.core import PolytropeEoS, MSUN_KM, freq_kHz
from via1.modes.fast import make_star, modulus_array
from via1.modes.fullgr import FullGRPolar, find_fmode, secant
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nc_for_mass
from via1.provenance import save_csv

RHOC = 1.28e-3 / MSUN_KM**2


def stars():
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2, dM_frac=0.3)
    yield "polytrope_dM0.3", make_star(eos, eos.K * RHOC**2, npts=2001)
    t, eos = load_eos("SLy4_L106")
    nc_max, _ = find_mmax(t, eos)
    yield "SLy4_L106_1.4", star_nc(t, eos, nc_for_mass(t, eos, 1.4, nc_max), 2001)


def const_mod(Marr):
    return lambda b, w: np.repeat(Marr[:, None].astype(complex), len(np.atleast_1d(w)), axis=1)


def weights():
    rows = []
    for name, st in stars():
        p = FullGRPolar(st)
        bg = p.bg
        w0, _ = find_fmode(p, "R")
        ef = p.eigenfunction(w0, "R")
        I = p.mode_integrals(w0, ef, "R")
        nd = ef["nodes"]
        R = st.R
        for c in (0.15, 0.3, 0.45, 0.6, 0.75, 0.85, 0.95, "uniform"):
            g = np.ones_like(bg.r) if c == "uniform" else np.exp(-0.5 * ((bg.r / R - c) / 0.05) ** 2)
            d = 0.02
            mod = const_mod(bg.MR * (1 + 1j * d * g))
            w1, _ = secant(lambda x: p.ain(x, mod), w0, w0 * (1 + 1e-5) + 1e-6j * w0)
            meas = (w1**2 - w0**2).imag
            pred = d * np.trapezoid(I["wD"] * (bg.MR * g)[nd], ef["r"]) / I["Kfl"]
            rows.append(dict(star=name, bump_centre=c, d=d, f_kHz=freq_kHz(w0.real), meas=meas, pred=pred,
                             R_k=meas / pred))
            print(rows[-1], flush=True)
        save_csv("modes_audit_fullgr_weights.csv", rows, __file__, dict(width=0.05))
    return rows


def c_eps(eps):
    return 1.0 / (np.sqrt(1 + eps**2) - eps)


def debye(ntau=9, nstep=5):
    rows = []
    for name, st in stars():
        p = FullGRPolar(st)
        bg = p.bg
        wU, _ = find_fmode(p, "U")
        wR, _ = find_fmode(p, "R")
        efR = p.eigenfunction(wR, "R")
        IR = p.mode_integrals(wR, efR, "R")
        # R_E from the uniform-bump response (first order), as in weights()
        d = 0.02
        w1, _ = secant(lambda x: p.ain(x, const_mod(bg.MR * (1 + 1j * d * (bg.MU - bg.MR) / bg.MR))),
                       wR, wR * (1 + 1e-5) + 1e-6j * wR)
        R_E = (w1**2 - wR**2).imag / (d * IR["D"] / IR["Kfl"])
        for wt in np.geomspace(0.05, 20, ntau):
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
            th2 = np.abs(ef["theta"]) ** 2
            wD = np.exp((bg.lam + bg.nu)[nd] / 2) * th2 * ef["r"] ** 2
            Kfl = p.mode_integrals(w, ef, deb)["Kfl"]
            Dd = np.trapezoid(wD * (bg.MU - bg.MR)[nd], ef["r"])
            Iim = np.trapezoid(wD * np.imag(ef["M"]), ef["r"])
            eps = Qv / 2
            B_ex = c_eps(eps) * 0.5 * Dd / ((w**2).real * Kfl)
            rows.append(dict(star=name, omega_tau=wt, f_kHz=freq_kHz(w.real), tau_GW_s=1 / (wre.imag * 2.99792458e5),
                             Qinv_visc=Qv, Qtilde_visc=Qt, B_GR=IR["B"], R_E=R_E, B_GR_eff=R_E * IR["B"],
                             B_exact_eff=R_E * B_ex, ratio_B=Qt / IR["B"], ratio_Beff=Qt / (R_E * IR["B"]),
                             ratio_Bex_eff=Qt / (R_E * B_ex),
                             identity_ratio=Qt * (w**2).real * Kfl / Iim, residual=res, Fc_GR=IR["Fc"]))
            print({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            save_csv("modes_audit_fullgr_dissipative.csv", rows, __file__, dict(ntau=ntau, nstep=nstep))
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("weights", "all"):
        weights()
    if what in ("debye", "all"):
        debye()
