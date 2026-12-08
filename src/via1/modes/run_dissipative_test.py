"""Phase 4.4: strong consistency test of the GR mode-level bound.

Solve the *dissipative* eigenvalue problem with complex Debye modulus
M(omega_loc) = MR + dM sum_i w_i i omega_loc tau_i/(1+i omega_loc tau_i), omega_loc = e^{-nu/2} omega,
sweep tau, and compare the measured Q^-1 = 2 Im(omega)/Re(omega) and Qt^-1 = Im(omega^2)/Re(omega^2)
with:
  B_U, B_R   first-order bound (1/2) int e^{(lam+nu)/2} dM theta^2 r^2 / (omega^2 K) evaluated
             with the real frozen / equilibrium eigenfunction;
  B_exact    the same with the *dissipative* (complex) eigenfunction and Re(omega^2)   [radial];
  B_rig      eigenfunction-free bound  q_max (1 + G_*/omega_R0^2)                        [radial];
and check the exact identity Im(omega^2) K = int e^{(lam+nu)/2} Im M |theta|^2 r^2 dr  [radial].
Roots are tracked by continuation in the relaxation strength s: M_s = MU + s (M_debye - MU).
Star: Gamma=2, K=100 polytrope (M=1.40 Msun), artificial constant dM/MR = f.
Usage: python -m via1.modes.run_dissipative_test [--quick]
"""
from __future__ import annotations

import sys
import numpy as np

from via1.modes.core import PolytropeEoS, MSUN_KM, freq_kHz
from via1.modes.fast import (Background, make_star, radial_shoot, cowling_shoot, real_roots,
                             complex_root, radial_integrals, cowling_integrals, modulus_array)
from via1.provenance import save_csv


def scaled_mod(debye, s):
    def m(bg, w):
        MU = modulus_array(bg, "U", w)
        return MU + s * (modulus_array(bg, debye, w) - MU)
    return m


NSTEP = 8


def track(shoot, w_start, debye, nstep=None):
    nstep = nstep or NSTEP
    w = complex(w_start)
    for s in np.linspace(0, 1, nstep + 1)[1:]:
        w = complex_root(lambda x: shoot(x, scaled_mod(debye, s)), w)
    res = abs(complex(shoot(np.array([w]), debye)[0]))
    return w, res


def radial_gravity_ratio(bg):
    """G_* = sup_r max(0, -G/W) with Chandrasekhar's weights (zeta variable)."""
    r, P, h, lam, nu, dP = bg.r, bg.P, bg.h, bg.lam, bg.nu, bg.dPdr
    W = np.exp((3 * lam + nu) / 2) * h / r**2
    G = np.exp((lam + 3 * nu) / 2) / r**2 * (4 * dP / r - dP**2 / h + 8 * np.pi * np.exp(lam) * P * h)
    return float(np.max(np.maximum(0.0, -G / W)))


def radial_exact(bg, w, mod):
    _, rr, ys, M = radial_shoot(bg, np.array([w]), mod, return_sol=True)
    sl = slice(None, None, 2)
    xi, DP, Mc = ys[:, 0, 0], ys[:, 1, 0], M[:, 0]
    th = -DP / Mc
    lam, nu, h, MU, MR = bg.lam[sl], bg.nu[sl], bg.h[sl], bg.MU[sl], bg.MR[sl]
    K = np.trapezoid(np.exp((3 * lam - nu) / 2) * h * np.abs(rr * xi) ** 2 * rr**2, rr)
    wD = np.exp((lam + nu) / 2) * np.abs(th) ** 2 * rr**2
    I_im = np.trapezoid(wD * Mc.imag, rr)
    D = np.trapezoid(wD * (MU - MR), rr)
    w2 = complex(w) ** 2
    return dict(identity_rel_err=abs(w2.imag * K - I_im) / abs(I_im), B_exact=0.5 * D / (w2.real * K))


def run(quick=False, fs=None, modes=("radial", "f"), ntau=None, chans=("1ch", "2ch"), N=2001, tag=""):
    rhoc = 1.28e-3 / MSUN_KM**2
    rows = []
    fs = fs or ([0.05, 1.0] if quick else [0.01, 0.05, 0.3, 1.0])
    ntau = ntau or (9 if quick else 21)
    outname = f"modes_dissipative_test{tag}.csv"
    for f in fs:
        eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2, dM_frac=f)
        st = make_star(eos, eos.K * rhoc**2, npts=N)
        bg = Background(st)
        R = st.R
        Gstar = radial_gravity_ratio(bg)
        qmax = f / (2 * np.sqrt(1 + f))
        for kind in modes:
            if kind == "radial":
                shoot = lambda w, mod="U": radial_shoot(bg, w, mod)
                integ = lambda w, mod: radial_integrals(bg, w, mod)
                grid = np.linspace(0.1 / R, 1.2 / R, 120)
            else:
                shoot = lambda w, mod="U": cowling_shoot(bg, w, 2, mod)
                integ = lambda w, mod: cowling_integrals(bg, w, 2, mod)
                grid = np.linspace(0.35 / R, 0.9 / R, 120)
            # fundamental: highest-amplitude lowest root; for Cowling the lowest root in this
            # window is the f-mode (g-modes of the frozen star lie at much lower frequency)
            wU = real_roots(lambda w: shoot(w, "U"), grid)[0]
            wR = real_roots(lambda w: shoot(w, "R"), grid)[0]
            BU, BR = integ(wU, "U"), integ(wR, "R")
            B_rig = qmax * (1 + Gstar / wR**2) if kind == "radial" else np.nan
            channels = ([("1ch", None)] if "1ch" in chans else []) +                 ([("2ch_ratio30", 30.0)] if ("2ch" in chans and not quick) else [])
            for chname, ratio in channels:
                for wt in np.geomspace(0.02, 50, ntau):
                    tc = wt / wU
                    if ratio is None:
                        debye = ("debye", [tc], [1.0])
                    else:
                        debye = ("debye", [tc / np.sqrt(ratio), tc * np.sqrt(ratio)], [0.5, 0.5])
                    w, res = track(shoot, wU, debye)
                    Qinv = 2 * w.imag / w.real
                    Qt = (w**2).imag / (w**2).real
                    ex = radial_exact(bg, w, debye) if kind == "radial" else dict(identity_rel_err=np.nan, B_exact=np.nan)
                    rows.append(dict(f=f, mode=kind, channels=chname, omega_tau=wt,
                                     f_kHz=freq_kHz(w.real), Qinv=Qinv, Qtilde_inv=Qt,
                                     B_U=BU["Qinv_bound"], B_R=BR["Qinv_bound"], B_exact=ex["B_exact"],
                                     B_rig=B_rig, identity_rel_err=ex["identity_rel_err"],
                                     Fc_U=BU["Fc"], Fc_R=BR["Fc"], q_max=qmax,
                                     fU_kHz=freq_kHz(wU), fR_kHz=freq_kHz(wR), residual=res))
                    print(f"f={f} {kind} {chname} wt={wt:.3g} fr={freq_kHz(w.real):.4f} Q^-1={Qinv:.5f} "
                          f"BU={BU['Qinv_bound']:.5f} BR={BR['Qinv_bound']:.5f} Bex={ex['B_exact']:.5f} "
                          f"Brig={B_rig:.4f} id={ex['identity_rel_err']:.1e} res={res:.1e}", flush=True)
            save_csv(outname, rows, __file__,
                     dict(eos="polytrope K=100 Gamma=2 rho_c=1.28e-3", npts=N, quick=quick, partial=True))
    save_csv(outname, rows, __file__,
             dict(eos="polytrope K=100 Gamma=2 rho_c=1.28e-3", npts=N, quick=quick))
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--f", type=float, nargs="*")
    ap.add_argument("--modes", nargs="*", default=["radial", "f"])
    ap.add_argument("--ntau", type=int)
    ap.add_argument("--chans", nargs="*", default=["1ch", "2ch"])
    ap.add_argument("--N", type=int, default=2001)
    ap.add_argument("--tag", default="")
    ap.add_argument("--nstep", type=int, default=8)
    a = ap.parse_args()
    NSTEP = a.nstep
    run(a.quick, a.f, a.modes, a.ntau, a.chans, a.N, a.tag)
