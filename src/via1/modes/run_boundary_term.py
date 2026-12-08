"""the surface boundary term of the radial energy identity.

Multiplying Chandrasekhar's equation by conj(zeta) and integrating over [0, r_b] gives
    omega^2 K(r_b) = int_0^{r_b} Pi_M |zeta'|^2 + int_0^{r_b} G |zeta|^2 - B(r_b),
    B(r) = Re/Im [conj(zeta) Pi_M zeta'] = e^{(lam+nu)/2} r^2 conj(xi_r) M theta = -e^{(lam+nu)/2} r^2 conj(xi_r) Delta P,
(zeta = r^2 e^{-nu/2} xi_r, theta = e^{nu/2} r^-2 zeta', Pi_M = e^{(lam+3nu)/2} M r^-2).
The proof drops B(R).  Here, for the tabulated cold EoSs (crust, table surface P_surf =
1.0001 P_table_min ~ 1e-12 MeV fm^-3) we quantify
  * B(r_b)/(omega^2 K) at radii where P = 10^k P_surf (k = 0..12) -> how fast B -> 0;
  * the identity residual  [omega^2 K - int Pi |zeta'|^2 - int G |zeta|^2]/(omega^2 K)  over the whole star;
  * the same for the imaginary part with a complex Debye modulus (omega tau = 1, tracked root);
  * sensitivity of omega and of the integrals to the surface cut (P_surf x 10^4, x 10^8).
Output: results/modes_audit_boundary_term.csv
"""
from __future__ import annotations

import numpy as np

from via1.eos.tables import cold_table
from via1.modes.core import TabulatedEoS, MEVFM3_TO_KM2, MSUN_KM, freq_kHz
from via1.modes.fast import Background, make_star, radial_shoot, real_roots
from via1.modes.run_dissipative_realistic import find_mmax, nc_for_mass, eig, track
from via1.provenance import save_csv

MODELS = ["SLy4", "DD2", "FSU2", "NL3", "SLy4_L106"]


def identity_terms(bg, w, mod):
    rr, xi, DP, Mc = eig(bg, w, mod)
    sl = slice(None, None, 2)
    lam, nu, h, P, dP = bg.lam[sl], bg.nu[sl], bg.h[sl], bg.P[sl], bg.dPdr[sl]
    xr = rr * xi
    th = -DP / Mc
    W = np.exp((3 * lam - nu) / 2) * h * rr**2
    G = np.exp((lam + 3 * nu) / 2) / rr**2 * (4 * dP / rr - dP**2 / h + 8 * np.pi * np.exp(lam) * P * h)
    zeta = rr**2 * np.exp(-nu / 2) * xr
    kin =np.exp((3 * lam - nu) / 2) * h * np.abs(xr) ** 2 * rr**2                 # = W_Ch |zeta|^2
    pot = np.exp((lam + nu) / 2) * Mc * np.abs(th) ** 2 * rr**2                     # = Pi_M |zeta'|^2
    grav = G * np.abs(zeta) ** 2
    Bloc = -np.exp((lam + nu) / 2) * rr**2 * np.conj(xr) * DP                          # conj(zeta) Pi zeta'
    return rr, P, kin, pot, grav, Bloc


def cumtrapz(y, x):
    return np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def analyse(bg, w, mod):
    rr, P, kin, pot, grav, Bloc = identity_terms(bg, w, mod)
    w2 = complex(w) ** 2
    Kc = cumtrapz(kin, rr)
    Ic = cumtrapz(pot, rr)
    Gc = cumtrapz(grav, rr)
    scale = abs(w2) * Kc[-1]
    resid = w2 * Kc - Ic - Gc + Bloc   # identity up to r_b: w^2 K = I + G - B(r_b)
    out = dict(w2K=scale, resid_total_re=float(np.real(resid[-1]) / scale),
               resid_total_im=float(np.imag(resid[-1]) / scale),
               B_R_re=float(np.real(Bloc[-1]) / scale), B_R_im=float(np.imag(Bloc[-1]) / scale))
    Ps = P[-1]
    for k in range(0, 13, 2):
        j = int(np.argmin(np.abs(np.log(P) - np.log(Ps * 10.0**k))))
        out[f"B_at_1e{k}Psurf"] = float(abs(Bloc[j]) / scale)
        out[f"rdepth_1e{k}Psurf_m"] = float((rr[-1] - rr[j]) * 1e3)
    return out


def run():
    rows = []
    for name in MODELS:
        t = cold_table(name)
        for cutfac in (1.0001, 1e4, 1e8):
            eos = TabulatedEoS.from_MeVfm3(t["P"], t["eps"], t["M_U"], t["M_R"], name=name, P_surf=t["P"][0] * cutfac)
            nc_max, Mmax = find_mmax(t, eos) if cutfac == 1.0001 else (nc_max, Mmax)
            for lab, Mt in (("1.4", 1.4), ("0.99Mmax", 0.99 * Mmax)):
                if cutfac == 1.0001:
                    nc = nc_for_mass(t, eos, Mt, nc_max)
                else:
                    nc = [r_ for r_ in rows if r_["model"] == name and r_["target"] == lab][0]["nc_fm3"]
                st = make_star(eos, np.interp(nc, t["n"], t["P"]) * MEVFM3_TO_KM2, npts=2001, P_stop_rel=None)
                bg = Background(st)
                R = st.R
                roots = real_roots(lambda w: radial_shoot(bg, w, "R"), np.linspace(0.005 / R, 3.0 / R, 600))
                rU = real_roots(lambda w: radial_shoot(bg, w, "U"), np.linspace(0.005 / R, 3.0 / R, 600))
                for k, mode in enumerate(("F", "H1")):
                    base = dict(model=name, target=lab, P_surf_MeVfm3=t["P"][0] * cutfac, nc_fm3=nc,
                                M=st.M / MSUN_KM, R_km=R, mode=mode)
                    a = analyse(bg, roots[k], "R")
                    rows.append(dict(base, case="real_MR", f_kHz=freq_kHz(roots[k]), **a))
                    if cutfac == 1.0001:
                        deb = ("debye", [1.0 / rU[k]], [1.0])
                        w, res, _, ovl, _ = track(bg, rU[k], deb)
                        a = analyse(bg, w, deb)
                        rows.append(dict(base, case="debye_wt1", f_kHz=freq_kHz(w.real), **a))
                    print({kk: (f"{v:.3e}" if isinstance(v, float) else v) for kk, v in rows[-1].items()}, flush=True)
                save_csv("modes_audit_boundary_term.csv", rows, __file__, dict(models=MODELS))
    return rows


if __name__ == "__main__":
    run()
