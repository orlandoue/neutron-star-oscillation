"""Full-GR polar (even-parity) non-radial oscillations: Lindblom & Detweiler (1983, ApJS 53, 73)
in the corrected form of Detweiler & Lindblom (1985, ApJ 292, 12), with the exterior Zerilli
equation for the outgoing-wave (quasi-normal-mode) condition.

Conventions (as in LD/DL85; G=c=1, km).  Background ds^2 = -e^nu dt^2 + e^lam dr^2 + r^2 dOmega^2.
Perturbations ~ exp(i omega t) Y_lm (so a damped mode has Im omega > 0 and an outgoing wave is
exp(i omega (t - r_*))):
    ds^2 = -e^nu (1 + r^l H0 Y) dt^2 - 2 i omega r^{l+1} H1 Y dt dr + e^lam (1 - r^l H0 Y) dr^2
           + r^2 (1 - r^l K Y) dOmega^2,
    xi^r = r^{l-1} e^{-lam/2} W Y,    xi_theta = -r^l V d_theta Y,   xi_phi = -r^l V d_phi Y,
    Delta P = -r^l e^{-nu/2} X Y      (Lagrangian pressure perturbation).
Interior equations (DL85 Eqs. 3-6 with gamma p -> M, the complex bulk modulus n dP/dn):
    H1' = -[l+1 + 2m e^lam/r + 4 pi r^2 e^lam (p - eps)] H1/r + e^lam [H0 + K - 16 pi (eps+p) V]/r
    K'  = H0/r + l(l+1) H1/(2r) - [(l+1)/r - nu'/2] K - 8 pi (eps+p) e^{lam/2} W/r
    W'  = -(l+1) W/r + r e^{lam/2} [e^{-nu/2} X/M - l(l+1) V/r^2 + H0/2 + K]
    X'  = -l X/r + (eps+p) e^{nu/2} { (1/r - nu'/2) H0/2 + [r omega^2 e^{-nu} + l(l+1)/(2r)] H1/2
           + (3 nu'/2 - 1/r) K/2 - l(l+1) nu' V/(2 r^2)
           - [4 pi (eps+p) e^{lam/2} + omega^2 e^{lam/2 - nu} - r^2 (r^-2 e^{-lam/2} nu')'/2] W/r }
with the algebraic relations
    H0 [3m + (l+2)(l-1) r/2 + 4 pi r^3 p] = 8 pi r^3 e^{-nu/2} X
           - [l(l+1)(m + 4 pi r^3 p)/2 - omega^2 r^3 e^{-(lam+nu)}] H1
           + [(l+2)(l-1) r/2 - omega^2 r^3 e^{-nu} - e^lam (m + 4 pi r^3 p)(3m - r + 4 pi r^3 p)/r] K,
    X = omega^2 (eps+p) e^{-nu/2} V - p' e^{(nu-lam)/2} W/r + (eps+p) e^{nu/2} H0/2 .
Comoving compression: theta = -Delta n/n = -Delta P/M = r^l e^{-nu/2} X/M  (times Y).
Centre (regular): H0 = K, V = -W/l, H1 = [2 l K + 16 pi (eps+p) W]/[l(l+1)],
    X = (eps+p) e^{nu/2} {[4 pi (eps + 3p)/3 - omega^2 e^{-nu}/l] W + K/2}.
Surface: X = 0.
Cross-check of the transcription: the interior equations, the two algebraic relations and the
metric-Zerilli matrix below agree term by term with the reproduction in Pradhan, Chatterjee, Lanoye &
Jaikumar, PRC 106, 015805 (2022), arXiv:2203.03141, Eqs. (17)-(22), (30), after the change of sign
convention (H, K, H1)_theirs = -(H0, K, H1)_LD of their metric ansatz (their Eq. 15).
Exterior: Zerilli function Z with (matrix Q of arXiv:2203.03141 Eq. 30, LD normalisation)
    r^l K       = a(r) Z + dZ/dr_*,          a = [lb(lb+1) r^2 + 3 lb M r + 6 M^2]/[r^2 (lb r + 3M)]
    r^{l+1} H1  = b(r) Z + r^2/(r-2M) dZ/dr_*, b = [lb r^2 - 3 lb M r - 3 M^2]/[(r-2M)(lb r + 3M)]
    lb = (l-1)(l+2)/2;  d^2Z/dr_*^2 + [omega^2 - V_Z] Z = 0.
This transformation is *checked numerically* against direct integration of the vacuum LD
equations (tests/test_modes_fullgr.py), so that a transcription error would be detected.
QNM condition: amplitude of the ingoing solution exp(+i omega r_*) sum a_n r^-n vanishes,
using an asymptotic series matched at large radius.

Interior integration: fixed-step RK4 on the TOV grid (odd number of points; midpoint nodes as
in fast.py), two regular solutions outward from the centre and three solutions (X=0) inward from
the surface, matched at an interior node.  Vectorised over trial frequencies.
"""
from __future__ import annotations

import numpy as np

from .core import Star, MSUN_KM, freq_kHz
from .fast import Background, modulus_array, make_star


# ------------------------------------------------------------------------------------------
class GRBackground(Background):
    """fast.Background plus the extra background functions needed by the LD system."""

    def __init__(self, st: Star):
        super().__init__(st)
        r, m, P, e = self.r, self.m, self.P, self.eps
        f = 1 - 2 * m / r
        A = m + 4 * np.pi * r**3 * P
        dA = 4 * np.pi * r**2 * e + 12 * np.pi * r**2 * P + 4 * np.pi * r**3 * self.dPdr
        df = -8 * np.pi * r * e + 2 * m / r**2
        # S = r^-2 e^{-lam/2} nu' = 2 A /(r^4 f^{1/2});  Qterm = r^2 S'/2
        dS = 2 * (dA / (r**4 * np.sqrt(f)) - 4 * A / (r**5 * np.sqrt(f)) - A * df / (2 * r**4 * f**1.5))
        self.Qterm = 0.5 * r**2 * dS
        self.A = A


def _rk4_idx(f, r, idx, y0):
    """RK4 along the node list idx (consecutive entries differ by 2, midpoint idx+-1).
    f(j, y) -> dy/dr at grid point j.  Returns y at each node of idx."""
    ys = np.empty((len(idx),) + y0.shape, dtype=complex)
    y = y0.astype(complex)
    ys[0] = y
    for i in range(len(idx) - 1):
        j0, j2 = idx[i], idx[i + 1]
        j1 = (j0 + j2) // 2
        hs = r[j2] - r[j0]
        k1 = f(j0, y)
        k2 = f(j1, y + 0.5 * hs * k1)
        k3 = f(j1, y + 0.5 * hs * k2)
        k4 = f(j2, y + hs * k3)
        y = y + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys[i + 1] = y
    return ys


class LDInterior:
    """Interior LD system for degree l on a GRBackground, vectorised over omega."""

    def __init__(self, bg: GRBackground, l=2):
        self.bg = bg
        self.l = l

        b = bg
        r, m, P, h, nu, lam, A = b.r, b.m, b.P, b.h, b.nu, b.lam, b.A
        L = l * (l + 1)
        self.L = L
        den = 3 * m + 0.5 * (l + 2) * (l - 1) * r + 4 * np.pi * r**3 * P
        # H0 = cX X + (cH1a + w2 cH1b) H1 + (cKa + w2 cKb) K
        self.cX = 8 * np.pi * r**3 * np.exp(-nu / 2) / den
        self.cH1a = -0.5 * L * A / den
        self.cH1b = r**3 * np.exp(-(lam + nu)) / den
        self.cKa = (0.5 * (l + 2) * (l - 1) * r - np.exp(lam) * A * (3 * m - r + 4 * np.pi * r**3 * P) / r) / den
        self.cKb = -r**3 * np.exp(-nu) / den
        # V = (vX X + vW W + vH H0)/w2
        self.vX = np.exp(nu / 2) / h
        self.vW = np.exp(nu / 2) / h * b.dPdr * np.exp((nu - lam) / 2) / r
        self.vH = -0.5 * np.exp(nu)
        el, el2, en2 = np.exp(lam), np.exp(lam / 2), np.exp(nu / 2)
        e, dnu, Qt = b.eps, b.dnudr, b.Qterm
        self.a11 = -(l + 1 + 2 * m * el / r + 4 * np.pi * r**2 * el * (P - e)) / r
        self.a1H = el / r
        self.a1V = -16 * np.pi * h * el / r
        self.k1 = 0.5 * L / r
        self.kK = -((l + 1) / r - 0.5 * dnu)
        self.kW = -8 * np.pi * h * el2 / r
        self.wW = -(l + 1) / r
        self.wX = r * el2 / en2           # times 1/M
        self.wV = -r * el2 * L / r**2
        self.wH = 0.5 * r * el2
        self.wK = r * el2
        self.xX = -l / r
        g = h * en2
        self.xH = g * 0.5 * (1 / r - 0.5 * dnu)
        self.xH1a = g * 0.25 * L / r
        self.xH1b = g * 0.5 * r / en2**2
        self.xK = g * 0.5 * (1.5 * dnu - 1 / r)
        self.xV = -g * 0.5 * L * dnu / r**2
        self.xWa = -g * (4 * np.pi * h * el2 - Qt) / r
        self.xWb = -g * el2 / en2**2 / r

    def H0_V(self, j, w2, H1, K, W, X):
        H0 = self.cX[j] * X + (self.cH1a[j] + w2 * self.cH1b[j]) * H1 + (self.cKa[j] + w2 * self.cKb[j]) * K
        V = (self.vX[j] * X + self.vW[j] * W + self.vH[j] * H0) / w2
        return H0, V

    def rhs_factory(self, w2, M):
        s = self

        def f(j, y):
            H1, K, W, X = y
            H0, V = s.H0_V(j, w2, H1, K, W, X)
            dH1 = s.a11[j] * H1 + s.a1H[j] * (H0 + K) + s.a1V[j] * V
            dK = H0 / s.bg.r[j] + s.k1[j] * H1 + s.kK[j] * K + s.kW[j] * W
            dW = s.wW[j] * W + s.wX[j] * X / M[j] + s.wV[j] * V + s.wH[j] * H0 + s.wK[j] * K
            dX = (s.xX[j] * X + s.xH[j] * H0 + (s.xH1a[j] + w2 * s.xH1b[j]) * H1 + s.xK[j] * K
                  + s.xV[j] * V + (s.xWa[j] + w2 * s.xWb[j]) * W)
            return np.array([dH1, dK, dW, dX])
        return f

    def centre_values(self, w2):
        """Two regular centre solutions: (W0, K0) = (1, +h0) and (1, -h0) (LD83 choice)."""
        b, l = self.bg, self.l
        h0, e0, p0, nu0 = b.h[0], b.eps[0], b.P[0], b.nu[0]
        out = []
        for K0 in (h0, -h0):
            W0 = 1.0
            H10 = (2 * l * K0 + 16 * np.pi * h0 * W0) / (l * (l + 1))
            X0 = h0 * np.exp(nu0 / 2) * ((4 * np.pi / 3 * (e0 + 3 * p0) - w2 * np.exp(-nu0) / l) * W0 + 0.5 * K0)
            out.append(np.array([H10 + 0 * w2, K0 + 0 * w2, W0 + 0 * w2, X0]))
        return out


class FullGRPolar:
    """Full-GR l-pole polar QNMs of a Star.

    mod: modulus specification as in fast.modulus_array ("U", "R", ("debye", taus, weights), callable).
    jm:  matching node (even index); default the even node nearest r = R/2.
    """

    def __init__(self, st: Star, l=2, jm=None, nzer=2000, rfar_fac=60.0, nser=14):
        self.st = st
        self.bg = GRBackground(st)
        self.l = l
        self.ld = LDInterior(self.bg, l)
        n = len(self.bg.r)
        if jm is None:
            jm = int(np.argmin(abs(self.bg.r - 0.5 * st.R)))
            jm -= jm % 2
        self.jm = jm
        self.idx_out = np.arange(0, jm + 1, 2)
        self.idx_in = np.arange(n - 1, jm - 1, -2)
        self.nzer = nzer + (nzer % 2)
        self.rfar_fac = rfar_fac
        self.nser = nser

    # -- interior --------------------------------------------------------------------------
    def interior(self, w, mod="U", full=False):
        """Return surface values (H1, K) of the unique (up to scale) interior solution that is
        regular at the centre and has X(R)=0, for each omega in w.  If full, also return the
        eigenfunction on all even nodes."""
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        w2 = w**2
        M = modulus_array(self.bg, mod, w)
        r = self.bg.r
        nw = len(w)
        # batch the 2 centre solutions and the 3 surface solutions along the last axis
        f2 = self.ld.rhs_factory(np.tile(w2, 2), np.tile(M, (1, 2)))
        yc = _rk4_idx(f2, r, self.idx_out, np.concatenate(self.ld.centre_values(w2), axis=1))
        sols_c = [yc[:, :, :nw], yc[:, :, nw:]]
        f3 = self.ld.rhs_factory(np.tile(w2, 3), np.tile(M, (1, 3)))
        y0 = np.zeros((4, 3 * nw), dtype=complex)
        for k in range(3):
            y0[k, k * nw:(k + 1) * nw] = 1.0
        ys = _rk4_idx(f3, r, self.idx_in, y0)
        sols_s = [ys[:, :, k * nw:(k + 1) * nw] for k in range(3)]
        # matching at jm:  c1 yc1 + c2 yc2 - d1 ys1 - d2 ys2 - d3 ys3 = 0  (4 eqs, 5 unknowns)
        Amat = np.stack([sols_c[0][-1], sols_c[1][-1], -sols_s[0][-1], -sols_s[1][-1], -sols_s[2][-1]],
                        axis=-1)  # (4, nw, 5)
        Amat = np.transpose(Amat, (1, 0, 2))  # (nw, 4, 5)
        # column scaling for conditioning
        sc = np.max(np.abs(Amat), axis=1, keepdims=True)
        _, _, vh = np.linalg.svd(Amat / sc)
        c = np.conj(vh[:, -1, :]) / sc[:, 0, :]      # null vector (nw, 5)
        c = c / (c[:, 0] + c[:, 1])[:, None]           # normalise to W(0) = 1
        H1s, Ks, Ws = c[:, 2], c[:, 3], c[:, 4]
        if not full:
            return H1s, Ks
        yin = c[:, 0][None, None, :] * sols_c[0] + c[:, 1][None, None, :] * sols_c[1]
        yout = sum(c[:, 2 + k][None, None, :] * sols_s[k] for k in range(3))[::-1]
        y = np.concatenate([yin, yout[1:]], axis=0)       # nodes 0,2,...,n-1
        nodes = np.concatenate([self.idx_out, self.idx_in[::-1][1:]])
        mm = np.abs(sols_c[0][-1] - 0).max()
        match_err = np.max(np.abs(yin[-1] - yout[0]), axis=0) / np.max(np.abs(yin), axis=(0, 1))
        return H1s, Ks, nodes, y, M[nodes], match_err

    # -- exterior --------------------------------------------------------------------------
    def zerilli_from_metric(self, r, H1, K):
        """(Z, dZ/dr_*) from the LD-normalised surface values (r^l K, r^{l+1} H1)."""
        Mt, l = self.st.M, self.l
        lb = (l - 1) * (l + 2) / 2
        a = (lb * (lb + 1) * r**2 + 3 * lb * Mt * r + 6 * Mt**2) / (r**2 * (lb * r + 3 * Mt))
        b = (lb * r**2 - 3 * lb * Mt * r - 3 * Mt**2) / ((r - 2 * Mt) * (lb * r + 3 * Mt))
        Kt = r**l * K
        Ht = r ** (l + 1) * H1
        g = r**2 / (r - 2 * Mt)
        # Kt = a Z + Zs ; Ht = b Z + g Zs
        Z = (Ht - g * Kt) / (b - g * a)
        Zs = Kt - a * Z
        return Z, Zs

    def zerilli_potential(self, r):
        Mt, l = self.st.M, self.l
        lb = (l - 1) * (l + 2) / 2
        f = 1 - 2 * Mt / r
        return f * (2 * lb**2 * (lb + 1) * r**3 + 6 * lb**2 * Mt * r**2 + 18 * lb * Mt**2 * r + 18 * Mt**3) / (
            r**3 * (lb * r + 3 * Mt) ** 2)

    def integrate_zerilli(self, w, Z0, Zs0, r0, r1):
        """RK4 in r for y = (Z, dZ/dr_*):  Z' = Zs/f,  Zs' = (V - w^2) Z / f."""
        Mt = self.st.M
        n = self.nzer
        rr = np.linspace(r0, r1, n + 1)
        y = np.array([Z0, Zs0], dtype=complex)
        w2 = w**2

        def F(r, y):
            f = 1 - 2 * Mt / r
            return np.array([y[1] / f, (self.zerilli_potential(r) - w2) * y[0] / f])
        for i in range(n):
            hs = rr[i + 1] - rr[i]
            k1 = F(rr[i], y)
            k2 = F(rr[i] + hs / 2, y + hs / 2 * k1)
            k3 = F(rr[i] + hs / 2, y + hs / 2 * k2)
            k4 = F(rr[i + 1], y + hs * k3)
            y = y + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y

    def series(self, w, sign):
        """Coefficients a_n of phi = sum a_n r^-n for Z = exp(-i sign w r_*) phi (sign=+1 outgoing)."""
        Mt, l = self.st.M, self.l
        lb = (l - 1) * (l + 2) / 2
        P = np.polynomial.polynomial
        q = P.polypow([3 * Mt, lb], 2)                       # (lb r + 3M)^2
        D = P.polymul([0, 0, 0, 1], q)                        # r^3 q
        P2 = P.polymul(P.polymul([0, 0, 1], [-2 * Mt, 1]), q)  # r^2 (r-2M) q
        ws = sign * w
        P1 = P.polysub(P.polymul([0, 2 * Mt], q), 2j * ws * D)  # 2M r q - 2 i w D
        P0 = -np.array([18 * Mt**3, 18 * lb * Mt**2, 6 * lb**2 * Mt, 2 * lb**2 * (lb + 1)], dtype=complex)

        def c(Pk, k):
            return Pk[k] if 0 <= k < len(Pk) else 0.0
        a = [1.0 + 0j]
        for n in range(1, self.nser + 1):
            S = 0j
            for m_, am in enumerate(a):
                S += c(P2, 6 - n + m_) * m_ * (m_ + 1) * am
                S += c(P1, 5 - n + m_) * (-m_) * am
                S += c(P0, 4 - n + m_) * am
            a.append(-S / (-n * c(P1, 5)))
        return np.array(a)

    def asym(self, w, r, sign):
        Mt = self.st.M
        rs = r + 2 * Mt * np.log(r / (2 * Mt) - 1)
        a = self.series(w, sign)
        n = np.arange(len(a))
        phi = np.sum(a * r ** (-n))
        dphi = np.sum(-n * a * r ** (-n - 1.0))
        f = 1 - 2 * Mt / r
        E = np.exp(-1j * sign * w * rs)
        return E * phi, E * (f * dphi - 1j * sign * w * phi)

    def residual(self, w, mod="U", return_parts=False):
        """A_in/A_out for each trial omega (zero at a QNM).  With return_parts, also the
        amplitudes (A_out, A_in) for an interior solution normalised to W(0)=1 (for real omega
        |A_in| = |A_out| and the resonance is the minimum of |A_out|)."""
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        H1, K = self.interior(w, mod)
        R = self.st.R
        Z0, Zs0 = self.zerilli_from_metric(R, H1, K)
        out = np.empty(len(w), dtype=complex)
        amps = np.empty((len(w), 2), dtype=complex)
        rfar = self.rfar_fac / np.min(np.abs(w.real))
        rfar = max(rfar, 30 * R)
        Zf, Zsf = self.integrate_zerilli(w, Z0, Zs0, R, rfar)
        for i, wi in enumerate(w):
            zo, zso = self.asym(wi, rfar, +1)
            zi, zsi = self.asym(wi, rfar, -1)
            A = np.array([[zo, zi], [zso, zsi]])
            Aout, Ain = np.linalg.solve(A, np.array([Zf[i], Zsf[i]]))
            out[i] = Ain / Aout
            amps[i] = Aout, Ain
        return (out, amps) if return_parts else out

    def ain(self, w, mod="U"):
        """Ingoing amplitude A_in(omega) for the interior solution normalised to W(0)=1:
        analytic in omega with a simple zero at the QNM (used for root finding; the ratio
        A_in/A_out has a nearby pole at conj(omega) and is ill-conditioned)."""
        _, amps = self.residual(w, mod, return_parts=True)
        return amps[:, 1]

    # -- eigenfunction and integrals -------------------------------------------------------
    def eigenfunction(self, w, mod="U"):
        """Eigenfunction at (complex) omega, normalised so that W(0) is real positive.
        Returns dict with r, H0, H1, K, W, X, V, xi_r (coordinate), theta, M and diagnostics."""
        w = complex(w)
        H1s, Ks, nodes, y, Mn, merr = self.interior(np.array([w]), mod, full=True)
        y = y[:, :, 0]
        b = self.bg
        H1, K, W, X = y.T
        H0, V = self.ld.H0_V(nodes, w**2, H1, K, W, X)
        ph = W[0] / abs(W[0])
        H0, H1, K, W, X, V = (q / ph for q in (H0, H1, K, W, X, V))
        r = b.r[nodes]
        l = self.l
        M = Mn[:, 0]
        theta = r**l * np.exp(-b.nu[nodes] / 2) * X / M
        xi_r = r ** (l - 1) * np.exp(-b.lam[nodes] / 2) * W
        Vc = -r**l * V            # Cowling-code convention: xi^A = Vc r^-2 grad^A Y
        return dict(r=r, nodes=nodes, H0=H0, H1=H1, K=K, W=W, X=X, V=V, Vc=Vc, xi_r=xi_r,
                    theta=theta, M=M, match_err=float(merr[0]))

    def mode_integrals(self, w, ef=None, mod="U"):
        """Ceiling integrals with the fluid kinetic energy at infinity
             K_fl = int (eps+p) e^{(lam-nu)/2} [e^lam |xi^r|^2 + l(l+1)|Vc|^2/r^2] r^2 dr
             D    = int e^{(lam+nu)/2} dM |theta|^2 r^2 dr,  E_c = int e^{(lam+nu)/2} M_R |theta|^2 r^2 dr
             B = D /(2 Re(w^2) K_fl),  F_c = E_c/(Re(w^2) K_fl).
        K_fl is NOT the full GR pulsation energy: the exact first-order normaliser is N_GR = K_fl/R_E with
        R_E measured by run_fullgr_fmode.response_ratio (R_E = 1 + O(C), 1.15-1.33 for C = 0.15-0.29);
        energy-normalised quantities are R_E*B and R_E*F_c (see paper/proofs/mode_bound_GR.tex)."""
        ef = ef or self.eigenfunction(w, mod)
        b, l = self.bg, self.l
        nd = ef["nodes"]
        r = ef["r"]
        lam, nu, h, MU, MR = b.lam[nd], b.nu[nd], b.h[nd], b.MU[nd], b.MR[nd]
        Kfl = np.trapezoid(h * np.exp((lam - nu) / 2) * (np.exp(lam) * np.abs(ef["xi_r"])**2
                                                         + l * (l + 1) * np.abs(ef["Vc"])**2 / r**2) * r**2, r)
        wD = np.exp((lam + nu) / 2) * np.abs(ef["theta"])**2 * r**2
        D = np.trapezoid(wD * (MU - MR), r)
        Ec = np.trapezoid(wD * MR, r)
        EcM = np.trapezoid(wD * np.real(ef["M"]), r)
        q = (MU - MR) / (2 * np.sqrt(MU * MR))
        Dt = np.trapezoid(wD * q * np.real(ef["M"]), r)
        w2 = (complex(w) ** 2).real
        return dict(Kfl=Kfl, D=D, B=0.5 * D / (w2 * Kfl), Fc=Ec / (w2 * Kfl), Fc_M=EcM / (w2 * Kfl),
                    B_tan=Dt / (w2 * Kfl), wD=wD)


# ------------------------------------------------------------------------------------------
def secant(fun, w0, w1=None, tol=1e-12, maxit=60):
    g = lambda x: complex(fun(np.array([x]))[0])
    a = complex(w0)
    b = complex(w1) if w1 is not None else a * (1 + 1e-4) + 1e-6j * abs(a)
    fa, fb = g(a), g(b)
    for _ in range(maxit):
        if fb == fa:
            break
        c = b - fb * (b - a) / (fb - fa)
        a, fa, b, fb = b, fb, c, g(c)
        if abs(b - a) < tol * abs(b):
            break
    return b, abs(fb)


def find_fmode(prob: FullGRPolar, mod="U", w_guess=None, ngrid=60):
    """Locate the l=2 f-mode QNM: scan |A_out| (interior normalised to W(0)=1) on the real axis
    around the guess (or over [0.6, 2.2] sqrt(M/R^3)), take the deepest minimum, refine with the
    complex secant on A_in(omega)."""
    R = prob.st.R
    if w_guess is None:
        wk = np.sqrt(prob.st.M / R**3)          # Kelvin scale; f-mode at ~1.0-1.3 wk for C = 0-0.3
        ws = np.linspace(0.6 * wk, 2.2 * wk, ngrid)
    else:
        ws = np.linspace(0.85 * w_guess, 1.15 * w_guess, ngrid)
    _, amps = prob.residual(ws, mod, return_parts=True)
    v = np.abs(amps[:, 0])
    i = int(np.argmin(v[1:-1])) + 1
    # parabolic refinement of the minimum of |A_out|^2 on the real axis
    y0, y1, y2 = v[i - 1] ** 2, v[i] ** 2, v[i + 1] ** 2
    dw = ws[1] - ws[0]
    den = y0 - 2 * y1 + y2
    w0 = ws[i] + (0.5 * dw * (y0 - y2) / den if den > 0 else 0.0)
    w, _ = secant(lambda x: prob.ain(x, mod), w0, w0 * (1 + 1e-4) + 1e-4j * w0)
    return w, abs(complex(prob.residual(np.array([w]), mod)[0]))


def tidal_love(st: Star):
    """Static l=2 Love number k2 and Lambda = 2 k2/(3 C^5) (Hinderer 2008).  The sound speed is the
    background-consistent dP/deps of the TOV profile itself (finite differences on the grid), NOT the
    tabulated M_R/(eps+P): for the glued crust-core tables the two differ by up to a factor ~4 in the
    gap between the last crust and the first core table points, which biased Lambda by up to 60%
    Integrates the Riccati equation for y = r H'/H on the TOV grid."""
    r, m, P, e = st.r, st.m, st.P, st.eps
    h = e + P
    lam = -np.log(1 - 2 * m / r)
    el = np.exp(lam)
    dnu = 2 * (m + 4 * np.pi * r**3 * P) / (r * (r - 2 * m))
    with np.errstate(divide="ignore", invalid="ignore"):
        cs2 = np.gradient(P, e)
    bad = ~np.isfinite(cs2) | (cs2 <= 0)
    cs2[bad] = (st.MR / h)[bad]
    Qf = 4 * np.pi * el * (5 * e + 9 * P + h / cs2) - 6 * el / r**2 - dnu**2
    Ff = el * (1 + 4 * np.pi * r**2 * (P - e))

    def g(j, y):
        return -(y**2 + y * Ff[j] + r[j] ** 2 * Qf[j]) / r[j]
    idx = np.arange(0, len(r), 2)
    ys = _rk4_idx(lambda j, y: np.array([g(j, y[0])]), r, idx, np.array([2.0 + 0j]))
    y = ys[-1, 0].real
    C = st.M / st.R
    num = 8 * C**5 / 5 * (1 - 2 * C) ** 2 * (2 + 2 * C * (y - 1) - y)
    den = (2 * C * (6 - 3 * y + 3 * C * (5 * y - 8))
           + 4 * C**3 * (13 - 11 * y + C * (3 * y - 2) + 2 * C**2 * (1 + y))
           + 3 * (1 - 2 * C) ** 2 * (2 - y + 2 * C * (y - 1)) * np.log(1 - 2 * C))
    k2 = num / den
    return dict(k2=k2, Lambda=2 * k2 / (3 * C**5), y=y, C=C)


# --- published f-mode relations (verified against the original papers)
def chan2014_Momega(Lam):
    """Chan, Sham, Leung & Lin, PRD 90, 124023 (2014), arXiv:1408.3789, Eq. (3.5) and Table I (l=2):
    M omega_2 = sum a_j (ln Lambda)^j, omega = Re of the QNM angular frequency, G=c=1."""
    a = [1.820e-1, -6.836e-3, -4.196e-3, 5.215e-4, -1.857e-5]
    x = np.log(Lam)
    return sum(c * x**j for j, c in enumerate(a))


def ak98_fkHz(M_msun, R_km):
    """Andersson & Kokkotas, MNRAS 299, 1059 (1998), gr-qc/9711088: f(kHz) = 0.78 + 1.635 sqrt(Mbar/Rbar^3),
    Mbar = M/1.4 Msun, Rbar = R/10 km."""
    return 0.78 + 1.635 * np.sqrt((M_msun / 1.4) / (R_km / 10) ** 3)
