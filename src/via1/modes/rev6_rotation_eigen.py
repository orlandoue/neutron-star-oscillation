"""rotational correction to the compressional fraction F_c of the l=|m|=2 f-mode, eigenfunction included.

Closes the open item of mode_bound_GR.tex ("Rotation"): rev4/rev5 (rotation_fc.py, rev5_modes_misc.py) used only the
frequency term -2 delta omega_c/omega_0 from the Doneva et al. (2013) fits; here the full change of F_c (frequency and
eigenfunction) is computed for uniformly rotating stars.

Method (chosen as the most rigorous one feasible with the existing relativistic-Cowling machinery)
---------------------------------------------------------------------------------------------------
Relativistic Cowling (delta g_ab = 0) on the spherical TOV background, uniform rotation Omega, slow-rotation metric
ds^2 = -e^nu dt^2 + e^lam dr^2 + r^2 dtheta^2 + r^2 sin^2theta (dphi - omega(r) dt)^2 with Hartle's frame dragging
omega(r).  All operator coefficients are kept to first order in Omega and omega (Coriolis and frame dragging);
terms O(Omega^2) (centrifugal deformation, O(Omega^2) metric) are neglected.  The dependence on the eigenfrequency is
kept exactly: the truncated problem is solved as a nonlinear (quadratic) eigenvalue problem, not perturbatively.

Derivation.  With u^a = e^{-nu/2}(1,0,0,Omega), the acceleration is a_a = 2 u^b d_[b u_a]
(no Christoffels), u_phi = r^2 sin^2theta varpi e^{-nu/2}, varpi = Omega - omega(r).  Linearising the Euler equation
(eps+P) a_a = -(delta_a^b + u_a u^b) d_b P with delta u^i = e^{-nu/2} D_t xi^i, D_t = d_t + Omega d_phi
(Lagrangian displacement, gauge xi^t = 0), and the Lagrangian compression theta = -Delta n/n = -(1/2) q^ab Delta g_ab,
one finds, for xi ~ exp(i m phi - i sigma t) with sigma the frequency in the frame corotating with the fluid:
  r:     rho~[-sigma^2 e^lam xi^r + i sigma A sin^2th xi^phi]          = -d_r dP - nu'/2 (d eps + dP)
  theta: rho~[-sigma^2 r^2 xi^th + 2 i sigma varpi r^2 s c xi^phi]       = -d_th dP
  phi:   rho~[-sigma^2 r^2 s^2 xi^phi - i sigma A s^2 xi^r - 2 i sigma varpi r^2 s c xi^th] = -i k dP
  theta_c = r^-2 e^{-lam/2}(e^{lam/2} r^2 xi^r)' + (1/s) d_th(s xi^th) + i k xi^phi,   Delta P = -M_R theta_c
with rho~ = (eps+P) e^{-nu}, s = sin th, c = cos th, A = 2 r varpi + r^2 varpi' - r^2 varpi nu',
k = m - sigma r^2 s^2 varpi e^{-nu}.  The Newtonian limit is the standard rotating-frame Coriolis problem; for
Omega = 0 these are exactly the equations of core.py / fast.py.  The Coriolis operator is Hermitian and the k-terms
enter the force and the compression symmetrically, so the truncated problem is self-adjoint (real sigma; checked).
Two relativistic O(Omega sigma R^2) terms (the e^{-nu} s^2 varpi sigma pieces of k, from delta u^t) are kept.  Their
form differs between the Eulerian-continuity and the Delta g derivations by O(Omega^2) only; the self-adjoint form
(both with sigma) is used.

Truncation.  Even-parity sequence for m = +-2: polar l = 2,4,...,2 nP (xi^r = sum W_l Y_l, r^2 xi^A = V_l grad^A Y_l,
dP = sum p_l Y_l) and axial l = 3,5,...,2 nA+1 (r^2 xi^A = U_l eps^AB d_B Y_l).  Galerkin projection on the same
basis, angular integrals by Gauss-Legendre quadrature (exact for the polynomial integrands).  The horizontal
components (V, U) are algebraic and are eliminated at every radius; the 2 nP radial ODEs for (W_l, p_l) are
integrated with the fixed-grid RK4 of fast.py (same grid, same centre start), nP independent regular solutions,
and sigma is a root of det[Delta P_l(R)] (complex secant, continuation in Omega from the Omega = 0 Cowling root).

Quantities (SAME definitions as the non-rotating code, all components included):
  K  = int (eps+P) e^{(lam-nu)/2} [e^lam sum|W_l|^2 + (sum l(l+1)|V_l|^2 + sum l(l+1)|U_l|^2)/r^2] r^2 dr
  E  = int e^{(lam+nu)/2} M_R sum|Theta_l|^2 r^2 dr,  D = same with dM = M_U - M_R
  F_c = E/(sigma^2 K),  B = D/(2 sigma^2 K)        (sigma: comoving frequency)
For a rotating star the first-order damping rate is NOT D/(2 sigma K): the normaliser of the quadratic eigenproblem
contains the Coriolis term.  We therefore also measure the damping directly: modulus M_R + i delta dM, complex root,
B_resp = |Im sigma| /(Re sigma * delta)  (Richardson in delta), which equals B at Omega = 0 (checked).  The factor
applied to Q_min is B_resp(Omega)/B(0) in the comoving frame, and also given with the inertial-frame frequency
(Q_in = |sigma_in|/(2|Im sigma|), sigma_in = sigma + m Omega).

Frame dragging: Hartle's equation (r^4 j varpi')' + 4 r^3 j' varpi = 0, j = e^{-(nu+lam)/2}, varpi'(0) = 0,
Omega = varpi(R) + R varpi'(R)/3.  Variant "none" (varpi = Omega) is run as a diagnostic.

Branches: m = +2 is the prograde (co-rotating) mode, m = -2 the retrograde (counter-rotating) one in this convention
(pattern speed sigma_in/m).  Doneva et al. (2013) fits (arXiv:1305.7197, Eqs. 21, 24, 29), used for comparison only:
counter  sigma_c/sigma_0 = 1 + 0.402 x - 0.406 x^2;  co  1 - 0.235 x - 0.358 x^2;  x = Omega/Omega_K,
Omega_K/2pi [kHz] = 1.716 sqrt(Mbar/Rbar^3) - 0.189.  Their stars include rotational deformation (O(Omega^2)); ours do
not, so agreement is expected only at small x.

Factor applied to Q_min: the physically appropriate one is Bresp_factor_comoving (exact first-order damping of
the rotating mode per comoving radian).  As a conservative envelope we use factor_used = max(F_c ratio, B ratio,
Bresp comoving) and quote Q_min with it (the inertial-frame factor is reported, not used: see summary()); Qmin_rot_resp uses Bresp comoving only.
Hybrid Q_min: Q_min(Omega) = Q_min^GR(0) / factor_Cowling(Omega), i.e. the full-GR non-rotating ceiling of Table III
divided by the rotational factor computed in Cowling.  The 10 "unified" CompOSE rows have no Cowling f-mode root
(rev4); they take the factor of their glued twin (same model and target mass).

Outputs: results/modes_rev6_rotation.csv (per star, branch, Omega), results/modes_rev6_rotation_validation.json,
         results/modes_rev6_rotation_summary.json; checkpoint results/modes_rev6_rotation_points.jsonl.
Usage: python -m via1.modes.rev6_rotation_eigen [--validate] [--run] [--summary] [--workers 4]
"""
from __future__ import annotations

import csv
import json
import sys
from math import factorial

import numpy as np
from scipy.special import lpmv

from via1.modes.core import MSUN_KM, C_KM_S, freq_kHz
from via1.modes.fast import Background, cowling_shoot, real_roots, cowling_integrals
from via1.provenance import RESULTS, save_csv, save_json

FROT_KHZ = (0.5, 1.0)
OM_PATH_KHZ = tuple(round(0.05 * i, 2) for i in range(21))
NP_DEFAULT = 3
NTHETA = 48
DELTAS = (2e-3, 1e-3)
A_U = (0.402, -0.406)
A_S = (-0.235, -0.358)
CKPT = RESULTS / "modes_rev6_rotation_points.jsonl"


def kHz_to_kminv(f):
    return 2 * np.pi * f * 1e3 / C_KM_S


def fK_kHz(M, R):
    """Doneva et al. 2013 Eq. (29), non-rotating M [Msun], R [km]."""
    return 1.716 * np.sqrt((M / 1.4) / (R / 10.0) ** 3) - 0.189


# --- angular Galerkin matrices ------------------------------------------------------------
class Angular:
    """Even-parity basis for azimuthal number m: polar l = |m|, |m|+2, ...; axial l = |m|+1, |m|+3, ..."""

    def __init__(self, m=2, nP=NP_DEFAULT, nA=None, ntheta=NTHETA):
        nA = nP if nA is None else nA
        am = abs(m)
        self.m, self.nP, self.nA = m, nP, nA
        self.lP = np.array([am + 2 * i for i in range(nP)])
        self.lA = np.array([am + 1 + 2 * i for i in range(nA)])
        mu, w = np.polynomial.legendre.leggauss(ntheta)
        w = 2 * np.pi * w
        s = np.sqrt(1 - mu**2)

        def Y(l):
            N = np.sqrt((2 * l + 1) / (4 * np.pi) * factorial(l - am) / factorial(l + am))
            P = N * lpmv(am, l, mu)
            Pm1 = N * lpmv(am, l - 1, mu) if l - 1 >= am else 0 * mu
            dPdmu = (l * mu * P - (l + am) * Pm1) / (mu**2 - 1)
            return P, -s * dPdmu          # value and d/dtheta

        Ys = np.array([Y(l)[0] for l in self.lP]).T
        dYs = np.array([Y(l)[1] for l in self.lP]).T
        Ya = np.array([Y(l)[0] for l in self.lA]).T if nA else np.zeros((ntheta, 0))
        dYa = np.array([Y(l)[1] for l in self.lA]).T if nA else np.zeros((ntheta, 0))
        im = 1j * m
        sc = s * mu
        s2 = s**2
        nH = nP + nA
        # profiles of r^2 xi^theta (Th) and r^2 xi^phi (Ph) from X = (V, U)
        Th = np.hstack([dYs + 0j, (im / s)[:, None] * Ya])
        Ph = np.hstack([(im / s2)[:, None] * Ys, -(1 / s)[:, None] * dYa + 0j])
        # test functions (conjugated contravariant horizontal vectors)
        tth = np.hstack([dYs + 0j, (-im / s)[:, None] * Ya])           # theta comps
        tph = np.hstack([(-im / s2)[:, None] * Ys, -(1 / s)[:, None] * dYa + 0j])

        def hproj(Ft, Fp):  # Ft, Fp: (ntheta, ncols) covariant comps -> (nH, ncols)
            return (tth * w[:, None]).T @ Ft + (tph * w[:, None]).T @ Fp

        self.G_I = hproj(Th, s2[:, None] * Ph)                        # inertia (diag l(l+1))
        self.G_C = hproj(sc[:, None] * Ph, -sc[:, None] * Th)        # Coriolis (angular part)
        self.G_Ar = hproj(np.zeros((ntheta, nP)), s2[:, None] * Ys)   # A sin^2 xi^r in phi eq
        self.G_P = hproj(dYs + 0j, im * Ys)                           # grad dP
        self.G_Pk = hproj(np.zeros((ntheta, nP)), s2[:, None] * Ys)   # sin^2 dP in phi eq
        self.S_Phi = (Ys * w[:, None]).T @ (s2[:, None] * Ph)          # scalar projection of sin^2 Ph
        self.L = (self.lP * (self.lP + 1)).astype(float)
        self.LA = (self.lA * (self.lA + 1)).astype(float)
        self.nH = nH


# --- frame dragging ------------------------------------------------------------------------
def hartle_varpi(bg: Background, Omega):
    """varpi = Omega - omega(r) on the background grid (RK4 on the same odd grid, midpoints at odd nodes),
    and its derivative.  Returns (varpi, dvarpi, J)."""
    r = bg.r
    j = np.exp(-(bg.nu + bg.lam) / 2)
    src = 16 * np.pi * r**4 * j * np.exp(bg.lam) * bg.h   # y2' = 16 pi r^4 j e^lam h varpi (=-4 r^3 j' varpi)
    a = r**4 * j

    def f(k, y):
        return np.array([y[1] / a[k], src[k] * y[0]])

    n = (len(r) - 1) // 2
    y = np.array([1.0, 0.0])
    Y = np.empty((len(r), 2))
    Y[0] = y
    for i in range(n):
        k0, k1, k2 = 2 * i, 2 * i + 1, 2 * i + 2
        hs = r[k2] - r[k0]
        q1 = f(k0, y)
        q2 = f(k1, y + 0.5 * hs * q1)
        q3 = f(k1, y + 0.5 * hs * q2)
        q4 = f(k2, y + hs * q3)
        Y[k1] = y + 0.5 * hs * (q1 + q2) / 2   # midpoint estimate (only used for coefficients)
        y = y + hs / 6 * (q1 + 2 * q2 + 2 * q3 + q4)
        Y[k2] = y
    vp = Y[:, 0]
    dvp = Y[:, 1] / a
    R = r[-1]
    scale = Omega / (vp[-1] + R * dvp[-1] / 3)
    vp, dvp = vp * scale, dvp * scale
    J = R**4 * dvp[-1] / 6
    return vp, dvp, J


# --- the rotating Cowling problem ---------------------------------------------------------
class RotCowling:
    def __init__(self, st, m=2, nP=NP_DEFAULT, nA=None, drag="hartle", ntheta=NTHETA, krel=1.0):
        self.krel = krel        # multiplier of the two delta-u^t terms (diagnostic: 0 switches them off)
        self.bg = Background(st)
        self.st = st
        self.ang = Angular(m, nP, nA, ntheta)
        self.m = m
        self.drag = drag
        self.i_match = int(np.searchsorted(self.bg.r[::2], 0.5 * self.bg.r[-1]))
        self.set_Omega(0.0)

    def set_Omega(self, Omega):
        bg = self.bg
        self.Omega = Omega
        if self.drag == "hartle" and Omega != 0:
            self.vp, self.dvp, self.J = hartle_varpi(bg, Omega)
        else:
            self.vp, self.dvp, self.J = np.full_like(bg.r, Omega), np.zeros_like(bg.r), 0.0
        r = bg.r
        self.A = 2 * r * self.vp + r**2 * self.dvp - r**2 * self.vp * bg.dnudr

    def _coeffs(self, sigma, M):
        """Per-node matrices: X = Xw W + Xp p (X = (V,U)); ODE matrix Lmat (N, 2nP, 2nP)."""
        a, bg = self.ang, self.bg
        r, h, nu, lam = bg.r, bg.h, bg.nu, bg.lam
        nP = a.nP
        s = sigma
        H = -s**2 * a.G_I[None] + 2j * s * self.vp[:, None, None] * a.G_C[None]
        Rw = 1j * s * self.A[:, None, None] * a.G_Ar[None]
        Rp = -(np.exp(nu) / h)[:, None, None] * a.G_P[None] + 1j * s * self.krel * (r**2 * self.vp / h)[:, None, None] * a.G_Pk[None]
        sol = np.linalg.solve(H, np.concatenate([Rw, Rp], axis=2))
        Xw, Xp = sol[:, :, :nP], sol[:, :, nP:]
        PhiW = np.einsum("ij,njk->nik", a.S_Phi, Xw)
        PhiP = np.einsum("ij,njk->nik", a.S_Phi, Xp)
        I = np.eye(nP)
        Lr2 = (a.L[None, :, None] / r[:, None, None] ** 2)
        g = 1j * s * self.krel * np.exp(-nu) * self.vp
        rt = h * np.exp(-nu)
        Mi = (1 / M)[:, None, None]
        dP = bg.dPdr[:, None, None]
        # W' = cWW W + cWp p
        cWW = -(2 / r + bg.dlamdr / 2)[:, None, None] * I - dP * Mi * I + Lr2 * Xw[:, :nP] + g[:, None, None] * PhiW
        cWp = -Mi * I + Lr2 * Xp[:, :nP] + g[:, None, None] * PhiP
        # dEps = (h/M)(p + P' W) - eps' W ;  p' = s^2 e^lam rt W - i s rt A Phi / r^2 - nu'/2 (dEps + p)
        hn = (h / M)[:, None, None]
        dn = (bg.dnudr / 2)[:, None, None]
        cA = (1j * s * rt * self.A / r**2)[:, None, None]
        cpW = (s**2 * np.exp(lam) * rt)[:, None, None] * I - cA * PhiW - dn * (hn * dP * I - bg.depsdr[:, None, None] * I)
        cpp = -cA * PhiP - dn * (hn * I + I)
        Lm = np.concatenate([np.concatenate([cWW, cWp], axis=2), np.concatenate([cpW, cpp], axis=2)], axis=1)
        return Lm, Xw, Xp

    def modulus(self, delta=0.0):
        bg = self.bg
        return bg.MR + 1j * delta * (bg.MU - bg.MR)

    def shoot(self, sigma, delta=0.0, full=False):
        """Two-sided shooting.  Outward: nP regular centre solutions (same start as fast.py) up to r_m ~ R/2;
        inward: nP solutions regular at the surface (Delta P_l(R) = 0, W_l(R) = 1) down to r_m.  Residual:
        det[Y_out, -Y_in](r_m) with analytic column normalisation.  (A single outward shot is not usable for
        nP > 1: the non-resonant l >= 4 columns are dominated at the surface by the solution irregular at the
        surface, ~1e13 larger, and the eigenvector cancellation loses all precision.)"""
        a, bg = self.ang, self.bg
        nP = a.nP
        M = self.modulus(delta)
        Lm, Xw, Xp = self._coeffs(sigma, M)
        r = bg.r
        n = (len(r) - 1) // 2
        im = self.i_match
        r0 = r[0]
        Y = np.zeros((2 * nP, nP), complex)
        for i, l in enumerate(a.lP):
            Y[i, i] = r0 ** (l - 1)
            Y[nP + i, i] = sigma**2 * np.exp(-bg.nu[0]) * bg.h[0] * r0**l / l
        st_out = [Y]
        for i in range(im):
            j0, j1, j2 = 2 * i, 2 * i + 1, 2 * i + 2
            hs = r[j2] - r[j0]
            k1 = Lm[j0] @ Y
            k2 = Lm[j1] @ (Y + 0.5 * hs * k1)
            k3 = Lm[j1] @ (Y + 0.5 * hs * k2)
            k4 = Lm[j2] @ (Y + hs * k3)
            Y = Y + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            st_out.append(Y)
        Yo = Y / np.diag(Y[:nP])[None, :]
        Z = np.zeros((2 * nP, nP), complex)
        for i in range(nP):
            Z[i, i] = 1.0
            Z[nP + i, i] = -bg.dPdr[-1]
        st_in = [Z]
        for i in range(n - 1, im - 1, -1):
            j0, j1, j2 = 2 * i + 2, 2 * i + 1, 2 * i
            hs = r[j2] - r[j0]          # negative
            k1 = Lm[j0] @ Z
            k2 = Lm[j1] @ (Z + 0.5 * hs * k1)
            k3 = Lm[j1] @ (Z + 0.5 * hs * k2)
            k4 = Lm[j2] @ (Z + hs * k3)
            Z = Z + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            st_in.append(Z)
        Zi = Z / np.diag(Z[:nP])[None, :]
        Mt = np.hstack([Yo, -Zi])
        det = np.linalg.det(Mt)
        if not full:
            return det
        # eigenvector and profile on the even nodes
        _, sv, vh = np.linalg.svd(Mt)
        c = vh.conj()[-1]
        co = c[:nP] / np.diag(Y[:nP])
        ci = c[nP:] / np.diag(Z[:nP])
        prof_out = np.array(st_out) @ co                 # nodes 0..im
        prof_in = (np.array(st_in) @ ci)[::-1]           # nodes im..n
        prof = np.vstack([prof_out[:-1], prof_in])
        return det, sv, prof, Xw, Xp, M

    def root(self, s0, s1=None, delta=0.0, tol=1e-12, maxit=60):
        g = lambda x: self.shoot(x, delta)
        a = complex(s0)
        b = complex(s1) if s1 is not None else a * (1 + 1e-4) + (1e-7j * abs(a) if delta else 0)
        fa, fb = g(a), g(b)
        best = min((abs(fa), a), (abs(fb), b), key=lambda t: t[0])
        for _ in range(maxit):
            if fb == fa:
                break
            c = b - fb * (b - a) / (fb - fa)
            if not np.isfinite(c):
                break
            a, fa, b, fb = b, fb, c, g(c)
            if not np.isfinite(fb):
                break
            if abs(fb) < best[0]:
                best = (abs(fb), b)
            if abs(b - a) < tol * abs(b):
                break
        return best[1], best[0]

    def integrals(self, sigma):
        """Eigenfunction at the (real-modulus) root and the bound integrals with the non-rotating definitions."""
        a, bg = self.ang, self.bg
        nP = a.nP
        det, sv, y, Xw, Xp, M = self.shoot(sigma, 0.0, full=True)
        ev = slice(None, None, 2)
        r = bg.r[ev]
        W, p = y[:, :nP], y[:, nP:]
        X = np.einsum("nij,nj->ni", Xw[ev], W) + np.einsum("nij,nj->ni", Xp[ev], p)
        ph = W[-1, 0] / abs(W[-1, 0])
        W, p, X = W / ph, p / ph, X / ph
        V, U = X[:, :nP], X[:, nP:]
        Phi = X @ a.S_Phi.T
        Mr = np.real(M[ev])
        Theta = -(p + bg.dPdr[ev, None] * W) / Mr[:, None]
        lam, nu, h = bg.lam[ev], bg.nu[ev], bg.h[ev]
        hor = np.real(np.einsum("ni,ij,nj->n", X.conj(), a.G_I, X))
        K = np.trapezoid(h * np.exp((lam - nu) / 2) * (np.exp(lam) * np.sum(abs(W) ** 2, 1) + hor / r**2) * r**2, r)
        th2 = np.sum(abs(Theta) ** 2, 1)
        wD = np.exp((lam + nu) / 2) * th2 * r**2
        E = np.trapezoid(wD * Mr, r)
        D = np.trapezoid(wD * (bg.MU - bg.MR)[ev], r)
        s2 = np.real(sigma) ** 2
        # shares
        Kpol_r = np.trapezoid(h * np.exp((3 * lam - nu) / 2) * np.sum(abs(W) ** 2, 1) * r**2, r)
        Kax = np.trapezoid(h * np.exp((lam - nu) / 2) * np.sum(a.LA[None] * abs(U) ** 2, 1), r) if a.nA else 0.0
        El = [np.trapezoid(np.exp((lam + nu) / 2) * Mr * abs(Theta[:, i]) ** 2 * r**2, r) / E for i in range(nP)]
        Wl_surf = [abs(W[-1, i]) / abs(W[-1, 0]) for i in range(nP)]
        # imaginary residue of the eigenfunction phase (should vanish: real problem up to fixed phases)
        return dict(Fc=E / (s2 * K), B=0.5 * D / (s2 * K), E=E, D=D, K=K, K_axial_share=Kax / K,
                    K_radial_share=Kpol_r / K, E_share_l=El, W_surf_ratio_l=Wl_surf, smin=float(sv[-1] / sv[-2]),
                    r=r, W=W, V=V, U=U, Theta=Theta)

    def damping(self, sigma, deltas=DELTAS):
        """B_resp = |Im sigma|/(Re sigma * delta), Richardson-extrapolated to delta -> 0."""
        out = []
        for d in deltas:
            sc, res = self.root(sigma, delta=d)
            out.append(abs(sc.imag) / (sc.real * d))
        return 2 * out[1] - out[0], out


# --- stars -----------------------------------------------------------------------------------
def physical_rows():
    with open(RESULTS / "fullgr_rev4_modes.csv") as fh:
        rows = [r for r in csv.DictReader(l for l in fh if not l.startswith("#")) if r["set"] == "physical"]
    return rows


def build_star(model, nc, N=2001):
    from via1.modes.run_dissipative_realistic import load_eos, star_nc
    t, eos = load_eos(model)
    return star_nc(t, eos, nc, N)


def omega0_cowling(st):
    """Reproduces the rev4 Cowling root (first root with F_c < 1 in 0.3/R..1.2/R, modulus R)."""
    bg = Background(st)
    R = st.R
    rc = real_roots(lambda w: cowling_shoot(bg, w, 2, "R"), np.linspace(0.3 / R, 1.2 / R, 120))
    for w in rc:
        c = cowling_integrals(bg, w, 2, "R")
        if c["Fc"] < 1:
            return w, c
    return None, None


def track(st, m, Om_path_kHz, nP=NP_DEFAULT, drag="hartle", w0=None, deltas=DELTAS, want_damping=True,
          stop_kHz=None, krel=1.0):
    """Follow the f-mode from Omega = 0 along Om_path (kHz).  Returns list of dicts."""
    pr = RotCowling(st, m=m, nP=nP, drag=drag, krel=krel)
    if w0 is None:
        w0, _ = omega0_cowling(st)
    out = []
    hist = []
    for fr in Om_path_kHz:
        Om = kHz_to_kminv(fr)
        pr.set_Omega(Om)
        if len(hist) == 1 and hist[0][0] == 0.0 and fr != 0.0:
            # slope probe at a tiny rotation rate (not recorded) for a first-order predictor
            fp = 0.005 * np.sign(fr)
            pr.set_Omega(kHz_to_kminv(fp))
            sp, _ = pr.root(hist[0][1], tol=1e-11)
            hist.append((fp, complex(sp).real))
            pr.set_Omega(Om)
        if len(hist) >= 2:
            (f1, s1), (f2, s2) = hist[-2], hist[-1]
            guess = s2 + (s2 - s1) * (fr - f2) / (f2 - f1)
        elif hist:
            guess = hist[-1][1]
        else:
            guess = w0
        sig, res = pr.root(guess, tol=1e-11)
        sig = complex(sig)
        I = pr.integrals(sig.real)
        # continuity guard (mode identification along the continuation)
        jump = False
        if out:
            jump = bool(abs(sig.real - guess) > 0.02 * abs(guess) or not 0.7 < I["Fc"] / out[-1]["Fc"] < 1.43
                        or I["K_axial_share"] > 0.2)
        d = dict(m=m, nP=nP, drag=drag, frot_kHz=fr, Omega=Om, sigma=sig.real, sigma_imag_residual=sig.imag,
                 residual=res, f_c_kHz=freq_kHz(sig.real), f_in_kHz=freq_kHz(sig.real + m * Om),
                 sigma_in=sig.real + m * Om, varpi_c_over_Omega=float(pr.vp[0] / Om) if Om else np.nan,
                 varpi_R_over_Omega=float(pr.vp[-1] / Om) if Om else np.nan,
                 inertial_band=bool(abs(sig.real) < 2 * np.max(np.abs(pr.vp))) if Om else False, jump=jump,
                 **{k: I[k] for k in ("Fc", "B", "K_axial_share", "K_radial_share", "smin")},
                 E_share_l=[float(x) for x in I["E_share_l"]], W_surf_ratio_l=[float(x) for x in I["W_surf_ratio_l"]])
        if want_damping and fr in (0.0,) + tuple(FROT_KHZ):
            Bres, parts = pr.damping(sig.real, deltas)
            d.update(B_resp=Bres, B_resp_parts=parts)
        out.append(d)
        hist.append((fr, sig.real))
        if jump:
            break                       # f-mode lost (avoided crossing / mode change): stop, flagged
        if stop_kHz is not None and fr >= stop_kHz:
            break
    return out


# --- validation ------------------------------------------------------------------------------
VCKPT = RESULTS / "modes_rev6_rotation_validation_points.jsonl"


def _vcache():
    c = {}
    if VCKPT.exists():
        for line in VCKPT.read_text().splitlines():
            d = json.loads(line)
            c[d["key"]] = d["val"]
    return c


def vtrack(cache, key, *args, **kw):
    """track() with a checkpoint (validation is long)."""
    if key not in cache:
        cache[key] = track(*args, **kw)
        with VCKPT.open("a") as fh:
            fh.write(json.dumps(dict(key=key, val=cache[key]), default=float) + chr(10))
    return cache[key]


def validate():
    cache = _vcache()
    rows = physical_rows()
    sel = [r for r in rows if r["crust"] == "glued" and r["target"] in ("1.4", "0.99Mmax")
           and r["model"] in ("FSU2", "SLy4")]
    res = dict()
    # (1) Omega -> 0 limit vs stored Cowling numbers; and the m -> -m, Omega -> -Omega symmetry
    lim = []
    for r in sel:
        st = build_star(r["model"], float(r["nc_fm3"]))
        w0, c = omega0_cowling(st)
        pr = RotCowling(st, m=2, nP=3)
        s, _ = pr.root(w0)
        I = pr.integrals(s.real)
        Bres, parts = pr.damping(s.real)
        lim.append(dict(model=r["model"], target=r["target"], f_stored=float(r["f_Cow_R"]), f_new=freq_kHz(s.real),
                        Fc_stored=float(r["Fc_Cow"]), Fc_new=I["Fc"], B_stored=float(r["B_Cow"]), B_new=I["B"],
                        B_resp=Bres, B_resp_over_B=Bres / I["B"],
                        f_rel=freq_kHz(s.real) / float(r["f_Cow_R"]) - 1, Fc_rel=I["Fc"] / float(r["Fc_Cow"]) - 1,
                        B_rel=I["B"] / float(r["B_Cow"]) - 1))
        print("limit", lim[-1], flush=True)
    res["omega0_limit"] = lim
    # symmetry, truncation and grid convergence, frame-dragging variant, small-Omega slope
    conv = []

    def rec(r, tr, nP, N, drag, m):
        for d in tr:
            if d["frot_kHz"] in FROT_KHZ:
                conv.append(dict(model=r["model"], target=r["target"], m=m, nP=nP, N=N, drag=drag,
                                 frot_kHz=d["frot_kHz"], sigma_ratio=d["sigma"] / tr[0]["sigma"],
                                 Fc_ratio=d["Fc"] / tr[0]["Fc"], B_ratio=d["B"] / tr[0]["B"],
                                 K_axial_share=d["K_axial_share"], inertial_band=d["inertial_band"], jump=d["jump"]))
                print("conv", conv[-1], flush=True)

    for r in sel[:1] + sel[-1:]:
        nc = float(r["nc_fm3"])
        st = build_star(r["model"], nc)
        w0, _ = omega0_cowling(st)
        fK = fK_kHz(st.M / MSUN_KM, st.R)
        path = tuple(f for f in OM_PATH_KHZ if f <= min(fK, 1.0) + 1e-9)
        for m in (2, -2):
            for nP in (1, 2, 3, 4):
                rec(r, vtrack(cache, f"{r['model']}|{r['target']}|{m}|nP{nP}|N2001|hartle", st, m, path, nP=nP,
                              w0=w0, want_damping=False), nP, 2001, "hartle", m)
            st2 = build_star(r["model"], nc, N=4001)
            w02, _ = omega0_cowling(st2)
            print("N=4001 Omega=0: f", freq_kHz(w02), "vs N=2001", freq_kHz(w0), flush=True)
            rec(r, vtrack(cache, f"{r['model']}|{r['target']}|{m}|nP3|N4001|hartle", st2, m, path, nP=3, w0=w02,
                          want_damping=False), 3, 4001, "hartle", m)
            rec(r, vtrack(cache, f"{r['model']}|{r['target']}|{m}|nP3|N2001|none", st, m, path, nP=3, w0=w0,
                          drag="none", want_damping=False), 3, 2001, "none", m)
            rec(r, vtrack(cache, f"{r['model']}|{r['target']}|{m}|nP3|N2001|hartle_no_dut", st, m, path, nP=3,
                          w0=w0, krel=0.0, want_damping=False), 3, 2001, "hartle_no_dut", m)
        # symmetry (m, Omega) -> (-m, -Omega)
        p5 = tuple(f for f in OM_PATH_KHZ if f <= 0.5)
        sa = track(st, 2, p5, nP=3, w0=w0, want_damping=False)[-1]
        sb = track(st, -2, tuple(-f for f in p5), nP=3, w0=w0, want_damping=False)[-1]
        res.setdefault("symmetry", []).append(dict(
            model=r["model"], target=r["target"], frot_kHz=0.5, sigma_m2=sa["sigma"], sigma_mminus2_negOmega=sb["sigma"],
            Fc_m2=sa["Fc"], Fc_mminus2_negOmega=sb["Fc"], rel_sigma=sb["sigma"] / sa["sigma"] - 1,
            rel_Fc=sb["Fc"] / sa["Fc"] - 1))
        print("sym", res["symmetry"][-1], flush=True)
        # small-Omega slope (first order): sigma_c = sigma_0 - m C Omega; compare with the m-odd part of the
        # Doneva et al. linear coefficients, (0.402 + 0.235)/2 per unit x
        for m in (2, -2):
            pr = RotCowling(st, m=m, nP=3)
            sg = []
            for fp in (0.0, 0.005, 0.01):
                pr.set_Omega(kHz_to_kminv(fp))
                sg.append(complex(pr.root(w0, tol=1e-13)[0]).real)
            s0, s1, s2 = sg
            O1, O2 = kHz_to_kminv(0.005), kHz_to_kminv(0.01)
            slope = 2 * (s1 - s0) / O1 - (s2 - s0) / O2
            OK = kHz_to_kminv(fK)
            res.setdefault("slope", []).append(dict(
                model=r["model"], target=r["target"], m=m, dsigma_dOmega=slope, C=-slope / m,
                dratio_dx=slope * OK / s0, doneva_odd_part=-(A_U[0] - A_S[0]) / 2 * np.sign(m),
                doneva_linear=A_S[0] if m > 0 else A_U[0]))
            print("slope", res["slope"][-1], flush=True)
    res["convergence"] = conv
    save_json("modes_rev6_rotation_validation.json", res, __file__,
              dict(NTHETA=NTHETA, deltas=DELTAS, path_kHz=OM_PATH_KHZ))
    return res


# --- production run ------------------------------------------------------------------------
def _one_star(args):
    model, target, nc, nP = args
    st = build_star(model, nc)
    w0, c0 = omega0_cowling(st)
    out = []
    for m in (2, -2):
        fK = fK_kHz(st.M / MSUN_KM, st.R)
        tr = track(st, m, OM_PATH_KHZ, nP=nP, w0=w0, stop_kHz=min(fK, 1.0))
        for d in tr:
            d.update(model=model, target=target, nc_fm3=nc, M=st.M / MSUN_KM, R_km=st.R)
        out += tr
    return out


def run(workers=4, nP=NP_DEFAULT):
    rows = [r for r in physical_rows() if r["crust"] == "glued"]
    done = set()
    if CKPT.exists():
        for line in CKPT.read_text().splitlines():
            d = json.loads(line)
            done.add((d["model"], d["target"]))
    todo = [(r["model"], r["target"], float(r["nc_fm3"]), nP) for r in rows if (r["model"], r["target"]) not in done]
    print(f"{len(todo)} stars to do", flush=True)
    if workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, 4)) as ex:
            for res in ex.map(_one_star, todo):
                with CKPT.open("a") as fh:
                    for d in res:
                        fh.write(json.dumps(d, default=float) + "\n")
                print("done", res[0]["model"], res[0]["target"], flush=True)
    else:
        for a in todo:
            res = _one_star(a)
            with CKPT.open("a") as fh:
                for d in res:
                    fh.write(json.dumps(d, default=float) + "\n")
            print("done", a[:2], flush=True)


def doneva(a, x):
    return 1 + a[0] * x + a[1] * x**2


def floor_sig(x, n=2):
    """Round down to n significant figures (bounds round down)."""
    e = int(np.floor(np.log10(abs(x))))
    q = 10 ** (e - n + 1)
    return float(np.floor(x / q) * q)


def summary():
    pts = [json.loads(l) for l in CKPT.read_text().splitlines()]
    tab = physical_rows()
    P = {(d["model"], d["target"], d["m"], d["frot_kHz"]): d for d in pts}
    out, missing = [], []
    for t in tab:
        key = (t["model"], t["crust"], t["target"])
        Qgr = 1 / float(t["B_GR_eff"])
        M, R = float(t["M"]), float(t["R_km"])
        fK = fK_kHz(M, R)
        for m in (2, -2):
            z = P.get((t["model"], t["target"], m, 0.0))
            branch = "co" if m > 0 else "counter"
            for fr in FROT_KHZ:
                x = fr / fK
                d = P.get((t["model"], t["target"], m, fr))
                if d is None or z is None or d.get("jump"):
                    missing.append(dict(model=t["model"], crust=t["crust"], target=t["target"], branch=branch,
                                        frot_kHz=fr, x=x, status="beyond Kepler" if x > 1 else "lost/jump"))
                    continue
                fit = doneva(A_S if branch == "co" else A_U, x)
                s_rat = d["sigma"] / z["sigma"]
                Fc_rat = d["Fc"] / z["Fc"]
                freq_part = s_rat**-2
                B_rat = d["B"] / z["B"]
                Bresp_c = d["B_resp"] / z["B_resp"]
                # inertial frame (sigma_in = sigma_c + m Omega; the 'sigma_in' stored in early checkpoints had the
                # wrong sign, so it is recomputed here): Q_in = |sigma_in|/(2|Im sigma|).  Reported only: near the
                # CFS point of the counter-rotating branch sigma_in -> 0 and Q_in loses meaning as a per-cycle number.
                sig_in = d["sigma"] + m * d["Omega"]
                Bresp_in = Bresp_c * d["sigma"] / abs(sig_in)
                factor = max(Fc_rat, B_rat, Bresp_c)
                # envelope with the O(Omega^2) deformation effect on the frequency (not in our model): Doneva et al.
                # comoving frequency term times our eigenfunction parts (F_c and damping-response versions)
                eig_F, eig_B = Fc_rat / s_rat**-2, Bresp_c / s_rat**-2
                factor_env = max(factor, fit**-2 * max(eig_F, eig_B, 1.0)) if fit > 0 else np.nan
                out.append(dict(model=t["model"], crust=t["crust"], target=t["target"], M=M, R_km=R, branch=branch,
                                m=m, frot_kHz=fr, fK_kHz=fK, x=x, beyond_Kepler=bool(x > 1),
                                Omega_over_sigma0=d["Omega"] / z["sigma"], sigma_c_ratio=s_rat, doneva_fit_ratio=fit,
                                sigma_in_over_sigma0=sig_in / z["sigma"], inertial_band=d["inertial_band"],
                                Fc_factor=Fc_rat, freq_part=freq_part, eigen_part=Fc_rat / freq_part, B_factor=B_rat,
                                Bresp_factor_comoving=Bresp_c, Bresp_factor_inertial=Bresp_in,
                                Bresp0_over_B0=z["B_resp"] / z["B"], factor_used=factor,
                                K_axial_share=d["K_axial_share"], E_share_l4plus=1 - d["E_share_l"][0],
                                eigen_part_Bresp=eig_B, factor_env_doneva=factor_env,
                                Qmin_GR0=Qgr, Qmin_rot=Qgr / factor, Qmin_rot_resp=Qgr / Bresp_c,
                                Qmin_rot_env=Qgr / factor_env,
                                factor_source="own" if t["crust"] == "glued" else "glued twin",
                                varpi_c_over_Omega=d["varpi_c_over_Omega"], varpi_R_over_Omega=d["varpi_R_over_Omega"]))
    prm = dict(FROT_KHZ=FROT_KHZ, nP=NP_DEFAULT, NTHETA=NTHETA, deltas=DELTAS, path=OM_PATH_KHZ)
    save_csv("modes_rev6_rotation.csv", out, __file__, prm)
    rng = lambda k, L: [min(o[k] for o in L), max(o[k] for o in L)] if L else None
    summ = {}
    for fr in FROT_KHZ:
        for br in ("co", "counter"):
            ok = [o for o in out if o["frot_kHz"] == fr and o["branch"] == br and not o["beyond_Kepler"]]
            mn = min(ok, key=lambda o: o["Qmin_rot"]) if ok else None
            summ[f"frot_{fr}_{br}"] = dict(
                n=len(ok), missing=[(q["model"], q["crust"], q["target"], q["status"]) for q in missing
                                    if q["frot_kHz"] == fr and q["branch"] == br],
                n_inertial_band=sum(o["inertial_band"] for o in ok),
                **{k: rng(k, ok) for k in ("x", "Fc_factor", "freq_part", "eigen_part", "B_factor",
                                           "Bresp_factor_comoving", "Bresp_factor_inertial", "factor_used",
                                           "sigma_c_ratio", "doneva_fit_ratio", "K_axial_share", "E_share_l4plus",
                                           "eigen_part_Bresp", "factor_env_doneva")},
                Qmin_rot_env_min=min(o["Qmin_rot_env"] for o in ok) if ok else None,
                Qmin_rot_resp_min=min(o["Qmin_rot_resp"] for o in ok) if ok else None,
                Qmin_rot_min=mn["Qmin_rot"] if mn else None,
                Qmin_rot_min_rounded_down=floor_sig(mn["Qmin_rot"]) if mn else None,
                at=[mn["model"], mn["crust"], mn["target"], mn["factor_used"], mn["Qmin_GR0"]] if mn else None)
        both = [o for o in out if o["frot_kHz"] == fr and not o["beyond_Kepler"]]
        mn = min(both, key=lambda o: o["Qmin_rot"])
        summ[f"frot_{fr}_any"] = dict(Qmin_rot_min=mn["Qmin_rot"], Qmin_rot_min_rounded_down=floor_sig(mn["Qmin_rot"]),
                                      at=[mn["model"], mn["crust"], mn["target"], mn["branch"]],
                                      factor_max=max(o["factor_used"] for o in both),
                                      Qmin_rot_resp_min=min(o["Qmin_rot_resp"] for o in both),
                                      Qmin_rot_env_min=min(o["Qmin_rot_env"] for o in both),
                                      Qmin_rot_env_min_rounded_down=floor_sig(min(o["Qmin_rot_env"] for o in both)),
                                      env_at=min(both, key=lambda o: o["Qmin_rot_env"])["model"] + " " +
                                      min(both, key=lambda o: o["Qmin_rot_env"])["target"],
                                      factor_env_max=max(o["factor_env_doneva"] for o in both),
                                      Qmin_rot_resp_min_rounded_down=floor_sig(min(o["Qmin_rot_resp"] for o in both)))
    allok = [o for o in out if not o["beyond_Kepler"]]
    fmax = max(o["factor_used"] for o in allok)
    Qglob = min(1 / float(t["B_GR_eff"]) for t in tab)
    fenv = max(o["factor_env_doneva"] for o in allok)
    summ["global"] = dict(Qmin_GR0_min=Qglob, factor_max_any=fmax, Qmin_global_over_factor_max=Qglob / fmax,
                          factor_env_max_any=fenv, Qmin_global_over_factor_env_max=Qglob / fenv,
                          Qmin_global_over_factor_env_max_rounded_down=floor_sig(Qglob / fenv),
                          Qmin_rot_env_min_any=min(o["Qmin_rot_env"] for o in allok),
                          Qmin_global_over_factor_max_rounded_down=floor_sig(Qglob / fmax),
                          Qmin_rot_min_any=min(o["Qmin_rot"] for o in allok),
                          Qmin_rot_min_any_rounded_down=floor_sig(min(o["Qmin_rot"] for o in allok)),
                          n_missing=len(missing), missing_status=sorted({q["status"] for q in missing}),
                          inertial_band_rows=[(o["model"], o["crust"], o["target"], o["branch"], o["frot_kHz"])
                                              for o in allok if o["inertial_band"]],
                          max_sigma_imag_residual=max(abs(d["sigma_imag_residual"]) / d["sigma"] for d in pts),
                          max_Bresp0_over_B0_dev=max(abs(o["Bresp0_over_B0"] - 1) for o in out))
    save_json("modes_rev6_rotation_summary.json", dict(summary=summ, missing=missing), __file__, prm)
    print(json.dumps(summ, indent=1, default=float))
    return summ


if __name__ == "__main__":
    a = sys.argv[1:]
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    if "--validate" in a:
        validate()
    if "--run" in a:
        run(workers=w)
    if "--summary" in a:
        summary()
