"""QNM normalisation of the full-GR polar f-mode.

Three independent determinations of the first-order normaliser N_GR of the polar QNM
(perturbations ~ exp(i omega t) Y_lm, real Y with int Y^2 dOmega = 1, interior normalised to W(0)=1):

1. Bilinear (unconjugated) generalised norm, in the sense of Leung et al. [PRL 78, 2894 (1997),
   gr-qc/9903031, Eqs. (4)-(6)]: for any modulus perturbation dM,
       d(omega^2) <psi,psi> = int e^{(lam+nu)/2} dM theta^2 r^2 dr          (theta unconjugated)
   holds to first order with ONE complex number <psi,psi>, whatever dM (real or imaginary, any
   position).  We measure <psi,psi> = N_c from symmetric (+-d) real and imaginary localized bumps.
   Holomorphy check: N_c is the same for every bump and for real and imaginary dM.
2. Operational R_E of the paper: N_GR = K_fl / R_E with K_fl the (conjugated) fluid kinetic integral,
   R_E = Im d(omega^2) K_fl / int e^{(lam+nu)/2} Im dM |theta|^2 r^2 dr.
3. Energy balance with the gravitational-wave flux: if E = (1/2) Re(omega^2) N is the pulsation energy
   at infinity, then  Im(omega) Re(omega^2) N = P_GW  with the Martel-Poisson flux
   [PRD 71, 104003 (2005), gr-qc/0502028, Eq. (6.16)]
       dE/du = (1/64 pi) (l-1) l (l+1) (l+2) <|d Psi_even/du|^2>,
   averaged over a cycle for a real field Psi = Re(Psi_hat e^{i omega u}): <|dPsi/du|^2> = |omega|^2 |Psi_hat|^2 / 2.
   Psi_even is the Zerilli-Moncrief function of Martel-Poisson Eq. (4.23)
       Psi = 2r/(l(l+1)) [K~ + (2/Lambda)(r^a r^b h_ab - r r^a d_a K~)],  Lambda = (l-1)(l+2) + 6M/r,
   evaluated in Regge-Wheeler gauge (= the LD gauge) with h_rr = -e^lam r^l H0, K~ = -r^l K.
   The ratio Psi_MP / Z (Z = the LD-normalised Zerilli function used by fullgr.py) must be a constant;
   its constancy in r is checked and its value converts A_out into Psi_hat.
   N_flux = P_GW / (Im omega Re omega^2) is then an independent normaliser: it uses only the exterior
   radiation and the measured Im omega, not the response to a modulus perturbation.
"""
from __future__ import annotations

import numpy as np

from .fullgr import FullGRPolar, secant


def const_mod(Marr):
    return lambda b, w: np.repeat(np.asarray(Marr)[:, None].astype(complex), len(np.atleast_1d(w)), axis=1)


def bump(bg, R, c, width=0.05):
    if c == "uniform":
        return np.ones_like(bg.r)
    return np.exp(-0.5 * ((bg.r / R - c) / width) ** 2)


def root(p, mod, w0):
    w, _ = secant(lambda x: p.ain(x, mod), w0, w0 * (1 + 1e-5) + 1e-6j * w0, tol=1e-13)
    return w


def bilinear_norm(p, w0, ef, g, d=1e-3, kind="imag"):
    """N_c from symmetric (+-d) perturbations dM = (i or 1) d M_R g.  Returns (N_c, R_E_abs) where
    R_E_abs is the operational R_E from the same pair with |theta|^2 (only meaningful for kind='imag')."""
    bg = p.bg
    s = 1j if kind == "imag" else 1.0
    wp = root(p, const_mod(bg.MR * (1 + s * d * g)), w0)
    wm = root(p, const_mod(bg.MR * (1 - s * d * g)), w0)
    dw2 = 0.5 * (wp**2 - wm**2)
    nd, r = ef["nodes"], ef["r"]
    base = np.exp((bg.lam + bg.nu)[nd] / 2) * r**2 * (bg.MR * g)[nd]
    num_bil = s * d * np.trapezoid(base * ef["theta"] ** 2, r)
    num_abs = d * np.trapezoid(base * np.abs(ef["theta"]) ** 2, r)
    return num_bil / dw2, dw2, num_abs


def psi_over_Z(p, w, rs, Z0, Zs0):
    """Martel-Poisson Psi_even divided by the LD-normalised Zerilli function Z at radii rs (> R)."""
    Mt, l, R = p.st.M, p.l, p.st.R
    L = l * (l + 1)
    out = []
    for r1 in rs:
        Z, Zs = (Z0, Zs0) if r1 == R else p.integrate_zerilli(w, Z0, Zs0, R, r1)
        f = 1 - 2 * Mt / r1
        a = (((l - 1) * (l + 2) / 2) * (((l - 1) * (l + 2) / 2) + 1) * r1**2 + 3 * ((l - 1) * (l + 2) / 2) * Mt * r1
             + 6 * Mt**2) / (r1**2 * (((l - 1) * (l + 2) / 2) * r1 + 3 * Mt))
        lb = (l - 1) * (l + 2) / 2
        b = (lb * r1**2 - 3 * lb * Mt * r1 - 3 * Mt**2) / ((r1 - 2 * Mt) * (lb * r1 + 3 * Mt))
        Kt = a * Z + Zs                          # r^l K
        Ht = b * Z + r1**2 / (r1 - 2 * Mt) * Zs  # r^{l+1} H1
        K, H1 = Kt / r1**l, Ht / r1 ** (l + 1)
        w2 = w**2
        # vacuum algebraic relation for H0 (X = 0, m = M, P = 0, e^{-(lam+nu)} = 1, e^{-nu} = 1/f, e^lam = 1/f)
        den = 3 * Mt + 0.5 * (l + 2) * (l - 1) * r1
        H0 = (-(0.5 * L * Mt - w2 * r1**3) * H1
              + (0.5 * (l + 2) * (l - 1) * r1 - w2 * r1**3 / f - Mt * (3 * Mt - r1) / (r1 * f)) * K) / den
        dnu = 2 * Mt / (r1 * (r1 - 2 * Mt))
        dK = H0 / r1 + 0.5 * L * H1 / r1 - ((l + 1) / r1 - 0.5 * dnu) * K   # LD K' in vacuum (W = 0)
        d_rlK = r1**l * (dK + l * K / r1)
        Lam = (l - 1) * (l + 2) + 6 * Mt / r1
        Psi = -2 * r1 / L * (Kt + 2 * f / Lam * (r1**l * H0 - r1 * d_rlK))
        out.append(Psi / Z)
    return np.array(out)


def flux_norm(p, w0):
    """N_flux = P_GW/(Im w Re w^2) with the Martel-Poisson flux; also the Psi/Z constancy check."""
    R, l = p.st.R, p.l
    H1, K = p.interior(np.array([w0]), "R")
    Z0, Zs0 = p.zerilli_from_metric(R, H1[0], K[0])
    rs = [R, 3 * R, 10 * R, 40 * R]
    ratio = psi_over_Z(p, w0, rs, Z0, Zs0)
    _, amps = p.residual(np.array([w0]), "R", return_parts=True)
    Aout, Ain = amps[0]
    c = ratio[-1]
    Psi_hat = abs(c * Aout)
    P = (l - 1) * l * (l + 1) * (l + 2) / (64 * np.pi) * 0.5 * abs(w0) ** 2 * Psi_hat**2
    N = P / (w0.imag * (w0**2).real)
    spread = float(np.max(np.abs(ratio / ratio[-1] - 1)))
    return dict(N_flux=N, P_GW=P, psiZ=c, psiZ_spread=spread, Ain_over_Aout=abs(Ain / Aout))
