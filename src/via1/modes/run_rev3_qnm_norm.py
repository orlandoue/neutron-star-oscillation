"""QNM normalisation of the full-GR f-mode and bias test of R_E.

Parts (see qnm_norm.py for definitions)
  norm  : per star, (i) the bilinear generalised norm N_c from symmetric real and imaginary bumps
          dM = (1 or i) d M_R g_k (d = 1e-3; g_k Gaussian of width 0.05R at r/R = 0.45, 0.75, and uniform);
          (ii) the operational R_E = K_fl / N_GR from the same imaginary bumps (|theta|^2 form);
          (iii) N_flux from GW energy balance with the Martel-Poisson flux, and the check Psi_MP/Z = const.
          -> results/modes_rev3_qnm_norm.csv
  eta   : bias test, imaginary bumps dM = i eta M_R g (uniform and r/R = 0.75), eta = 1e-5 ... 1 (one-sided,
          continuation in eta).  Gamma_visc/Gamma_GW = Im(w_eta - w_0)/Im w_0.  Two estimators:
          R_E^(1) = Im(w_eta^2 - w_0^2) K_fl(0) / (eta int e^{(lam+nu)/2} M_R g |theta_0|^2 r^2 dr)  (equilibrium ef.)
          R_E^ex  = Im(w_eta^2 - w_0^2) K_fl(eta) / int e^{(lam+nu)/2} Im dM |theta_eta|^2 r^2 dr  (dissipative ef.)
          -> results/modes_rev3_bias_eta.csv
  debye : bias test with a full Debye modulus M = M_R + A (M_U - M_R) z/(1+z), z = i w_loc tau, polytropes with
          M_U = 2 M_R so that Delta M/M_R = A in {0.003, ..., 0.3}, omega tau in {0.3, 1, 3}; companion problem
          with Re M isolates the viscous part.
          R_E^ex = Im(w^2 - w_c^2) K_fl / int e^{(lam+nu)/2} Im M |theta|^2 r^2 dr (dissipative ef.)
          R_E^(1) = Im(w^2 - w_c^2) K_fl,c / int e^{(lam+nu)/2} Im M(w_c) |theta_c|^2 r^2 dr (companion ef.)
          -> results/modes_rev3_bias_debye.csv
Usage: python -m via1.modes.run_rev3_qnm_norm [norm|eta|debye]
"""
from __future__ import annotations

import sys
import numpy as np

from via1.modes.core import PolytropeEoS, MSUN_KM, freq_kHz
from via1.modes.fast import make_star, modulus_array
from via1.modes.fullgr import FullGRPolar, find_fmode, secant
from via1.modes.qnm_norm import const_mod, bump, root, bilinear_norm, flux_norm
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nc_for_mass
from via1.provenance import save_csv

POLY_RHOC = {"poly_C0.019": 1e-4, "poly_C0.065": 4e-4, "poly_C0.146": 1.28e-3, "poly_C0.20": 3e-3}


def poly_star(rhoc, dM=1.0):
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2, dM_frac=dM)
    return make_star(eos, eos.K * (rhoc / MSUN_KM**2) ** 2, npts=2001)


def real_star(name, Mt):
    t, eos = load_eos(name)
    nc_max, Mmax = find_mmax(t, eos)
    return star_nc(t, eos, nc_for_mass(t, eos, min(Mt, 0.99 * Mmax), nc_max), 2001)


def star_list(which):
    out = []
    for k in which:
        if k.startswith("poly"):
            out.append((k, lambda k=k: poly_star(POLY_RHOC[k])))
        else:
            name, m = k.rsplit("_", 1)
            out.append((k, lambda name=name, m=float(m): real_star(name, m)))
    return out


def fmt(row):
    return {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}


def part_norm():
    rows = []
    stars = star_list(["poly_C0.019", "poly_C0.065", "poly_C0.146", "poly_C0.20",
                       "SLy4_1.4", "SLy4_2.0", "SLy4_L106_1.4", "NL3_2.0"])
    for name, mk in stars:
        st = mk()
        p = FullGRPolar(st)
        w0, res = find_fmode(p, "R")
        ef = p.eigenfunction(w0, "R")
        Kfl = p.mode_integrals(w0, ef, "R")["Kfl"]
        fl = flux_norm(p, w0)
        base = dict(star=name, M=st.M / MSUN_KM, C=st.M / st.R, f_kHz=freq_kHz(w0.real), eps_GW=w0.imag / w0.real,
                    residual=res, Kfl=Kfl, N_flux=fl["N_flux"], R_E_flux=Kfl / fl["N_flux"],
                    psiZ_re=fl["psiZ"].real, psiZ_im=fl["psiZ"].imag, psiZ_spread=fl["psiZ_spread"])
        for c in (0.45, 0.75, "uniform"):
            g = bump(p.bg, st.R, c)
            Ni, dw2, na = bilinear_norm(p, w0, ef, g, kind="imag")
            Nr, _, _ = bilinear_norm(p, w0, ef, g, kind="real")
            rows.append(dict(base, bump=c, Nc_imag_re=Ni.real / Kfl, Nc_imag_im=Ni.imag / Kfl,
                             Nc_real_re=Nr.real / Kfl, Nc_real_im=Nr.imag / Kfl,
                             holo_dev=abs(Ni / Nr - 1), argN=float(np.angle(Ni)),
                             R_E_abs=dw2.imag * Kfl / na, R_E_bil=Kfl / Ni.real,
                             flux_vs_abs=(Kfl / fl["N_flux"]) / (dw2.imag * Kfl / na) - 1))
            print(fmt(rows[-1]), flush=True)
        save_csv("modes_rev3_qnm_norm.csv", rows, __file__, dict(d=1e-3, width=0.05, N=2001))
    return rows


def part_eta(stars=("poly_C0.019", "poly_C0.146", "poly_C0.20", "SLy4_2.0", "SLy4_L106_1.4"),
             skip=(), out="modes_rev3_bias_eta.csv"):
    """skip: (star, bump) pairs already computed (resume after interruption)."""
    rows = []
    etas = np.geomspace(1e-5, 1.0, 11)
    for name, mk in star_list(list(stars)):
        st = mk()
        p = FullGRPolar(st)
        bg = p.bg
        w0, _ = find_fmode(p, "R")
        ef0 = p.eigenfunction(w0, "R")
        Kfl0 = p.mode_integrals(w0, ef0, "R")["Kfl"]
        nd, r = ef0["nodes"], ef0["r"]
        wr = np.exp((bg.lam + bg.nu)[nd] / 2) * r**2
        for c in ("uniform", 0.75):
            if (name, c) in skip:
                continue
            g = bump(bg, st.R, c)
            # first-order reference R_E from symmetric +-1e-3 pair
            _, dw2, na = bilinear_norm(p, w0, ef0, g, d=1e-3, kind="imag")
            R_E0 = dw2.imag * Kfl0 / na
            w = w0
            for eta in etas:
                Marr = bg.MR * (1 + 1j * eta * g)
                mod = const_mod(Marr)
                w = root(p, mod, w)
                res = abs(complex(p.ain(np.array([w]), mod)[0]))
                ef = p.eigenfunction(w, mod)
                Kfl = p.mode_integrals(w, ef, mod)["Kfl"]
                dIm2 = (w**2 - w0**2).imag
                I0 = eta * np.trapezoid(wr * (bg.MR * g)[nd] * np.abs(ef0["theta"]) ** 2, r)
                Iex = np.trapezoid(wr * np.imag(ef["M"]) * np.abs(ef["theta"]) ** 2, r)
                rows.append(dict(star=name, C=st.M / st.R, bump=c, eta=eta, f_kHz=freq_kHz(w.real),
                                 Gv_over_GGW=(w - w0).imag / w0.imag, Qinv_visc=2 * (w - w0).imag / w.real,
                                 R_E0=R_E0, R_E1=dIm2 * Kfl0 / I0, R_E_ex=dIm2 * Kfl / Iex,
                                 dev1=dIm2 * Kfl0 / I0 / R_E0 - 1, dev_ex=dIm2 * Kfl / Iex / R_E0 - 1, ain=res))
                print(fmt(rows[-1]), flush=True)
            save_csv(out, rows, __file__, dict(etas=list(etas), width=0.05, N=2001))
    return rows


def part_debye(stars=("poly_C0.019", "poly_C0.146", "poly_C0.20"), wts=(0.3, 1.0, 3.0),
                out="modes_rev3_bias_debye.csv"):
    rows = []
    As = [0.003, 0.01, 0.03, 0.1, 0.2, 0.3]
    for name in stars:
        st = poly_star(POLY_RHOC[name], dM=1.0)       # M_U = 2 M_R; Delta M/M_R = A below
        p = FullGRPolar(st)
        bg = p.bg
        w0, _ = find_fmode(p, "R")
        ef0 = p.eigenfunction(w0, "R")
        Kfl0 = p.mode_integrals(w0, ef0, "R")["Kfl"]
        _, dw2, na = bilinear_norm(p, w0, ef0, np.ones_like(bg.r), d=1e-3, kind="imag")
        R_E0 = dw2.imag * Kfl0 / na
        for wt in wts:
            tau = wt / w0.real
            w, wc = w0, w0
            for A in As:
                def mD(b, ww, A=A):
                    wl = np.atleast_1d(ww)[None, :] * np.exp(-b.nu / 2)[:, None]
                    z = 1j * wl * tau
                    return b.MR[:, None] + A * (b.MU - b.MR)[:, None] * z / (1 + z) + 0j

                def mRe(b, ww, A=A):
                    return np.real(mD(b, ww, A)) + 0j
                w = root(p, mD, w)
                wc = root(p, mRe, wc)
                ef = p.eigenfunction(w, mD)
                efc = p.eigenfunction(wc, mRe)
                Kfl = p.mode_integrals(w, ef, mD)["Kfl"]
                Kflc = p.mode_integrals(wc, efc, mRe)["Kfl"]
                nd, r = ef["nodes"], ef["r"]
                wr = np.exp((bg.lam + bg.nu)[nd] / 2) * r**2
                ImMc = np.imag(mD(bg, np.array([wc]))[nd, 0])       # Im M at the companion (real-modulus) frequency
                dIm2 = (w**2 - wc**2).imag
                Iex = np.trapezoid(wr * np.imag(ef["M"]) * np.abs(ef["theta"]) ** 2, r)
                I1 = np.trapezoid(wr * ImMc * np.abs(efc["theta"]) ** 2, r)
                rows.append(dict(star=name, C=st.M / st.R, omega_tau=wt, dM_over_MR=A, f_kHz=freq_kHz(w.real),
                                 Gv_over_GGW=(w - wc).imag / wc.imag, Qinv_visc=2 * (w - wc).imag / w.real,
                                 R_E0=R_E0, R_E1=dIm2 * Kflc / I1, R_E_ex=dIm2 * Kfl / Iex,
                                 dev1=dIm2 * Kflc / I1 / R_E0 - 1, dev_ex=dIm2 * Kfl / Iex / R_E0 - 1,
                                 ain=abs(complex(p.ain(np.array([w]), mD)[0]))))
                print(fmt(rows[-1]), flush=True)
            save_csv(out, rows, __file__, dict(As=As, omega_tau=[0.3, 1, 3], N=2001))
    return rows


def part_debye_check(stars=("poly_C0.146", "poly_C0.20"), wt=1.0, As=(0.1, 0.3)):
    """Is the Debye deviation of R_E a damping bias or the O(Delta M) change of the background?  For the
    companion real modulus M' = Re M_D evaluated at the companion root (frozen as a real profile), measure the
    first-order R_E' of that background with symmetric imaginary bumps +-1e-3 M_R, and compare with the
    dissipative-eigenfunction R_E^ex of the Debye problem."""
    rows = []
    for name in stars:
        st = poly_star(POLY_RHOC[name], dM=1.0)
        p = FullGRPolar(st)
        bg = p.bg
        w0, _ = find_fmode(p, "R")
        tau = wt / w0.real
        w, wc = w0, w0
        for A in As:
            def mD(b, ww, A=A):
                wl = np.atleast_1d(ww)[None, :] * np.exp(-b.nu / 2)[:, None]
                z = 1j * wl * tau
                return b.MR[:, None] + A * (b.MU - b.MR)[:, None] * z / (1 + z) + 0j

            def mRe(b, ww, A=A):
                return np.real(mD(b, ww, A)) + 0j
            for a_ in np.linspace(0, A, 4)[1:]:
                w = root(p, lambda b, ww, a_=a_: mD(b, ww, a_), w)
                wc = root(p, lambda b, ww, a_=a_: mRe(b, ww, a_), wc)
            ef = p.eigenfunction(w, mD)
            Kfl = p.mode_integrals(w, ef, mD)["Kfl"]
            nd, r = ef["nodes"], ef["r"]
            wr = np.exp((bg.lam + bg.nu)[nd] / 2) * r**2
            R_ex = (w**2 - wc**2).imag * Kfl / np.trapezoid(wr * np.imag(ef["M"]) * np.abs(ef["theta"]) ** 2, r)
            Mp = np.real(mD(bg, np.array([wc]))[:, 0])          # frozen real background
            w1 = root(p, const_mod(Mp), wc)
            ef1 = p.eigenfunction(w1, const_mod(Mp))
            K1 = p.mode_integrals(w1, ef1, const_mod(Mp))["Kfl"]
            d = 1e-3
            wp = root(p, const_mod(Mp + 1j * d * bg.MR), w1)
            wm = root(p, const_mod(Mp - 1j * d * bg.MR), w1)
            num = d * np.trapezoid(np.exp((bg.lam + bg.nu)[ef1["nodes"]] / 2) * ef1["r"] ** 2 * bg.MR[ef1["nodes"]]
                                   * np.abs(ef1["theta"]) ** 2, ef1["r"])
            R_bg = 0.5 * (wp**2 - wm**2).imag * K1 / num
            rows.append(dict(star=name, omega_tau=wt, dM_over_MR=A, Gv_over_GGW=(w - wc).imag / wc.imag,
                             Qinv_visc=2 * (w - wc).imag / w.real, R_E_ex=R_ex, R_E_background=R_bg,
                             dev_vs_background=R_ex / R_bg - 1))
            print(fmt(rows[-1]), flush=True)
            save_csv("modes_rev3_bias_debye_check.csv", rows, __file__, dict(omega_tau=wt, As=list(As), d=1e-3))
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "norm"
    if what == "eta_resume":     # interrupted run: remaining (star, bump) pairs, separate output file
        part_eta(stars=("poly_C0.20", "SLy4_2.0", "SLy4_L106_1.4"), skip={("poly_C0.20", "uniform")},
                 out="modes_rev3_bias_eta_resume.csv")
    elif what == "debye_check":
        part_debye_check()
    elif what == "debye_resume":
        part_debye(stars=("poly_C0.20",), wts=(3.0,), out="modes_rev3_bias_debye_resume.csv")
    else:
        {"norm": part_norm, "eta": part_eta, "debye": part_debye}[what]()
