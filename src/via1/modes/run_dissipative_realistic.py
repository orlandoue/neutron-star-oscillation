"""dissipative GR radial eigenproblem with REALISTIC Delta M(r) profiles.

Cold beta-equilibrium tables (crust with Delta M = 0, core Delta M from the EoS), one Debye channel
    M(omega_loc) = M_R + Delta M z/(1+z),  z = i omega_loc tau,  omega_loc = e^{-nu/2} omega,
sweep omega tau (tau measured in units of 1/omega_U of the mode), track the root by continuation in
the relaxation strength s (M_s = M_U + s (M_Debye - M_U), s: 0 -> 1) starting from the frozen root.

Tracker diagnostics (new; failures are reported, not hidden):
  * residual      |DP(R)|/(3|M_c|) at the converged root (and after each continuation step);
  * overlap       min over steps of |<xi_s, xi_{s-1}>_K| / (|xi_s|_K |xi_{s-1}|_K), K-weighted
                  (branch continuity; flagged if < OVERLAP_MIN);
  * nodes         number of nodes of Re xi (must equal the frozen-mode node count: F 0, H1 1);
  * identity      relative error of Im(w^2) K = int e^{(lam+nu)/2} Im M |theta|^2 r^2 dr.
Bounds compared (all for Im(w^2)/Re(w^2) >= Q^-1):
  (i)   B_R      survey estimate, equilibrium (M_R) eigenfunction, eps = 0;
  (ii)  c B_ex   rigorous a-posteriori bound c(eps) * (1/2) int e^{(lam+nu)/2} dM |theta|^2 / (Re w^2 K),
                 dissipative eigenfunction;
  (iii) B_rig    eigenfunction-free bound q_max (1 + G_*/omega_R0^2).
Output: results/modes_audit_dissipative_realistic.csv (checkpointed after every row).
Usage: python -m via1.modes.run_dissipative_realistic [--quick]
"""
from __future__ import annotations

import sys
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from via1.eos.tables import cold_table
from via1.modes.core import TabulatedEoS, MEVFM3_TO_KM2, MSUN_KM, freq_kHz
from via1.modes.fast import (Background, make_star, radial_shoot, real_roots, complex_root,
                             radial_integrals, modulus_array)
from via1.modes.run_dissipative_test import radial_gravity_ratio, scaled_mod
from via1.provenance import save_csv

OVERLAP_MIN = 0.99
NSTEP = 8


def load_eos(name):
    t = cold_table(name)
    eos = TabulatedEoS.from_MeVfm3(t["P"], t["eps"], t["M_U"], t["M_R"], name=name, P_surf=t["P"][0] * 1.0001)
    return t, eos


def star_nc(t, eos, nc, N=2001):
    Pc = np.interp(nc, t["n"], t["P"]) * MEVFM3_TO_KM2
    return make_star(eos, Pc, npts=N, P_stop_rel=None)


def mass_of(t, eos, nc):
    return star_nc(t, eos, nc, N=801).M / MSUN_KM


def find_mmax(t, eos):
    lo, hi = 0.4, min(2.5, t["n"][-1])
    ncs = np.linspace(lo, hi, 25)
    Ms = [mass_of(t, eos, x) for x in ncs]
    i = int(np.argmax(Ms))
    a, b = ncs[max(i - 1, 0)], ncs[min(i + 1, len(ncs) - 1)]
    res = minimize_scalar(lambda x: -mass_of(t, eos, x), bounds=(a, b), method="bounded",
                          options=dict(xatol=1e-5))
    return float(res.x), -float(res.fun)


def nc_for_mass(t, eos, Mt, nc_max):
    return brentq(lambda x: mass_of(t, eos, x) - Mt, 0.15, nc_max, xtol=1e-7)


def nodes(xi):
    x = np.real(xi)
    x = x[np.abs(x) > 1e-8 * np.max(np.abs(x))]
    return int(np.sum(np.sign(x[1:]) != np.sign(x[:-1])))


def eig(bg, w, mod):
    _, rr, ys, M = radial_shoot(bg, np.array([w]), mod, return_sol=True)
    xi, DP, Mc = ys[:, 0, 0], ys[:, 1, 0], M[:, 0]
    return rr, xi, DP, Mc


def kweight(bg):
    sl = slice(None, None, 2)
    return np.exp((3 * bg.lam[sl] - bg.nu[sl]) / 2) * bg.h[sl]


def overlap(bg, rr, xa, xb):
    wk = kweight(bg) * rr**4
    ab = np.trapezoid(wk * np.conj(xa) * xb, rr)
    aa = np.trapezoid(wk * np.abs(xa) ** 2, rr)
    bb = np.trapezoid(wk * np.abs(xb) ** 2, rr)
    return float(abs(ab) / np.sqrt(aa * bb))


def track(bg, w_start, debye, nstep=NSTEP):
    shoot = lambda x, mod: radial_shoot(bg, x, mod)
    w = complex(w_start)
    rr, xprev, _, _ = eig(bg, w, "U")
    ovl_min, res_max = 1.0, 0.0
    for s in np.linspace(0, 1, nstep + 1)[1:]:
        mod = scaled_mod(debye, s)
        w = complex_root(lambda x: shoot(x, mod), w)
        res_max = max(res_max, abs(complex(shoot(np.array([w]), mod)[0])))
        _, xi, _, _ = eig(bg, w, mod)
        ovl_min = min(ovl_min, overlap(bg, rr, xprev, xi))
        xprev = xi
    res = abs(complex(shoot(np.array([w]), debye)[0]))
    return w, res, res_max, ovl_min, xprev


def exact_bound(bg, w, debye):
    rr, xi, DP, Mc = eig(bg, w, debye)
    sl = slice(None, None, 2)
    th = -DP / Mc
    lam, nu, h, MU, MR = bg.lam[sl], bg.nu[sl], bg.h[sl], bg.MU[sl], bg.MR[sl]
    K = np.trapezoid(np.exp((3 * lam - nu) / 2) * h * np.abs(rr * xi) ** 2 * rr**2, rr)
    wD = np.exp((lam + nu) / 2) * np.abs(th) ** 2 * rr**2
    I_im = np.trapezoid(wD * Mc.imag, rr)
    D = np.trapezoid(wD * (MU - MR), rr)
    w2 = complex(w) ** 2
    return dict(identity_rel_err=abs(w2.imag * K - I_im) / abs(I_im), B_exact=0.5 * D / (w2.real * K))


def c_eps(eps):
    return 1.0 / (np.sqrt(1 + eps**2) - eps)


def run(quick=False, models=("SLy4", "NL3", "FSU2"), ntau=17, N=2001):
    rows = []
    out = "modes_audit_dissipative_realistic%s.csv" % ("_quick" if quick else "")
    for name in (models[:1] if quick else models):
        t, eos = load_eos(name)
        nc_max, Mmax = find_mmax(t, eos)
        targets = [("1.4", 1.4), ("0.99Mmax", 0.99 * Mmax), ("0.998Mmax", 0.998 * Mmax)]
        if quick:
            targets = targets[:1]
        for lab, Mt in targets:
            nc = nc_for_mass(t, eos, Mt, nc_max)
            st = star_nc(t, eos, nc, N)
            bg = Background(st)
            R = st.R
            Gs = radial_gravity_ratio(bg)
            qmax = float(np.max((st.MU - st.MR) / (2 * np.sqrt(st.MU * st.MR))))
            gr = np.linspace(0.005 / R, 3.0 / R, 600)
            rU = real_roots(lambda w: radial_shoot(bg, w, "U"), gr)
            rR = real_roots(lambda w: radial_shoot(bg, w, "R"), gr)
            for k, mode in enumerate(("F", "H1")):
                wU, wR = rU[k], rR[k]
                nU = nodes(eig(bg, wU, "U")[1])
                nR = nodes(eig(bg, wR, "R")[1])
                BR = radial_integrals(bg, wR, "R")
                Brig = qmax * (1 + Gs / wR**2)
                for wt in np.geomspace(0.02, 50, 7 if quick else ntau):
                    debye = ("debye", [wt / wU], [1.0])
                    w, res, res_max, ovl, xi = track(bg, wU, debye)
                    ex = exact_bound(bg, w, debye)
                    eps = w.imag / w.real
                    Qinv = 2 * eps
                    Qt = (w**2).imag / (w**2).real
                    nd = nodes(xi)
                    flags = []
                    if res > 1e-8:
                        flags.append("residual")
                    if ovl < OVERLAP_MIN:
                        flags.append("overlap")
                    if nd != nU:
                        flags.append("nodes")
                    row = dict(model=name, target=lab, M=st.M / MSUN_KM, Mmax=Mmax, nc_fm3=nc, R_km=R, mode=mode,
                               omega_tau=wt, fU_kHz=freq_kHz(wU), fR_kHz=freq_kHz(wR), f_kHz=freq_kHz(w.real),
                               Qinv=Qinv, Qtilde_inv=Qt, B_R=BR["Qinv_bound"], Fc_R=BR["Fc"],
                               B_exact=ex["B_exact"], cB_exact=c_eps(eps) * ex["B_exact"], B_rig=Brig,
                               q_max=qmax, Gstar_over_wR2=Gs / wR**2,
                               ratio_R=Qt / BR["Qinv_bound"], ratio_exact=Qt / (c_eps(eps) * ex["B_exact"]),
                               ratio_rig=Qt / Brig, identity_rel_err=ex["identity_rel_err"],
                               residual=res, residual_max_steps=res_max, overlap_min=ovl,
                               nodes_U=nU, nodes_R=nR, nodes_diss=nd, flags=";".join(flags) or "ok")
                    rows.append(row)
                    print(f"{name} {lab} {mode} wt={wt:.3g} f={freq_kHz(w.real):.4f} Qt={Qt:.3e} BR={BR['Qinv_bound']:.3e} "
                          f"cBex={row['cB_exact']:.3e} Brig={Brig:.3e} id={ex['identity_rel_err']:.1e} "
                          f"res={res:.1e} ovl={ovl:.5f} nodes={nd}/{nU} {row['flags']}", flush=True)
                    save_csv(out, rows, __file__, dict(models=list(models), ntau=ntau, N=N, quick=quick,
                                                       nstep=NSTEP, overlap_min=OVERLAP_MIN, partial=True))
    save_csv(out, rows, __file__, dict(models=list(models), ntau=ntau, N=N, quick=quick, nstep=NSTEP,
                                       overlap_min=OVERLAP_MIN))
    return rows


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
