"""Relativistic stellar structure and oscillations with a (possibly complex) bulk modulus.

Units: G = c = 1, lengths in km, energy density / pressure / moduli in km^-2.
Conversion from MeV/fm^3 via MEVFM3_TO_KM2.  Masses in km (1 Msun = MSUN_KM).

Metric: ds^2 = -e^nu dt^2 + e^lambda dr^2 + r^2 dOmega^2.  Time dependence exp(i omega t):
a passive (dissipative) modulus has Im M > 0 and a damped mode has Im omega > 0.
Mode quality factor Q^-1 = 2 Im(omega)/Re(omega).

EoS interface: an object with callables of pressure P (km^-2):
    eps(P), MU(P), MR(P)   [frozen and equilibrium moduli n dP/dn]
plus attribute P_surf (pressure at which the star ends).

Equations
---------
TOV standard.
Radial (Chandrasekhar 1964; first-order form of Gondek-Rosinska, Haensel & Zdunik 1997) for
xi = Delta r / r and DP = Delta P, with Gamma P -> M (the bulk modulus n dP/dn):
    xi'  = -(3 xi + DP/M)/r - P' xi/(eps+P)
    DP'  = xi [w^2 e^{lam-nu}(eps+P) r - 4P' + P'^2 r/(eps+P) - 8 pi e^lam (eps+P) P r]
           + DP [P'/(eps+P) - 4 pi (eps+P) r e^lam]
    centre: DP = -3 M xi ; surface: DP = 0.
Comoving compression theta = -Delta n/n = -DP/M = e^{nu/2} r^-2 (r^2 e^{-nu/2} xi_r)'.
Non-radial, relativistic Cowling (delta g = 0), coordinate displacement xi^r, xi^A = V/r^2 grad^A Y:
    delta P = w^2 e^{-nu} (eps+P) V
    theta   = r^-2 (r^2 xi^r)' + lam'/2 xi^r - l(l+1) V / r^2 = -Delta P / M
    delta P' = w^2 e^{lam-nu}(eps+P) xi^r - nu'/2 (delta eps + delta P)
    delta eps = -(eps+P) theta - eps' xi^r
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# --- constants -----------------------------------------------------------------
G_CGS = 6.67430e-8
C_CGS = 2.99792458e10
MEV_FM3_TO_CGS = 1.602176634e33          # erg/cm^3 per MeV/fm^3
MEVFM3_TO_KM2 = MEV_FM3_TO_CGS * G_CGS / C_CGS**4 * 1e10   # cm^-2 -> km^-2
MSUN_KM = 1.476625                        # G Msun / c^2 in km
C_KM_S = 2.99792458e5


def freq_kHz(omega):
    """omega in km^-1 (c=1)  ->  frequency in kHz."""
    return np.real(omega) * C_KM_S / (2 * np.pi) / 1e3


# --- EoS wrappers ----------------------------------------------------------------
@dataclass
class TabulatedEoS:
    """Monotone table (all arrays in km^-2); log-log interpolation in P."""
    P: np.ndarray
    eps: np.ndarray
    MU_tab: np.ndarray
    MR_tab: np.ndarray
    name: str = "table"
    P_surf: float = field(default=None)

    def __post_init__(self):
        o = np.argsort(self.P)
        self.P, self.eps, self.MU_tab, self.MR_tab = (np.asarray(a, float)[o] for a in
                                                      (self.P, self.eps, self.MU_tab, self.MR_tab))
        self._lP = np.log(self.P)
        self._le = np.log(self.eps)
        self._lMU = np.log(self.MU_tab)
        self._lMR = np.log(self.MR_tab)
        if self.P_surf is None:
            self.P_surf = self.P[0] * 1.0000001

    def _i(self, P, ly):
        return np.exp(np.interp(np.log(P), self._lP, ly))

    def eps_of_P(self, P):
        return self._i(P, self._le)

    def MU(self, P):
        return self._i(P, self._lMU)

    def MR(self, P):
        return self._i(P, self._lMR)

    def deps_dP(self, P):
        """Background (equilibrium) d eps/dP = (eps+P)/MR."""
        return (self.eps_of_P(P) + P) / self.MR(P)

    @classmethod
    def from_MeVfm3(cls, P, eps, MU, MR, name="table", P_surf=None):
        k = MEVFM3_TO_KM2
        return cls(np.asarray(P) * k, np.asarray(eps) * k, np.asarray(MU) * k, np.asarray(MR) * k,
                   name=name, P_surf=None if P_surf is None else P_surf * k)


@dataclass
class PolytropeEoS:
    """P = K rho^Gamma, eps = rho + P/(Gamma-1).  M = n dP/dn = Gamma P (barotropic).
    Optional artificial relaxation strength: MR = Gamma P, MU = (1+dM_frac(P)) Gamma P."""
    K: float = 100.0
    Gamma: float = 2.0
    dM_frac: float | None = None   # constant fractional relaxation strength (for tests)
    name: str = "polytrope"
    P_surf: float = 1e-16

    def rho(self, P):
        return (P / self.K) ** (1 / self.Gamma)

    def eps_of_P(self, P):
        return self.rho(P) + P / (self.Gamma - 1)

    def MR(self, P):
        return self.Gamma * P

    def MU(self, P):
        f = 0.0 if self.dM_frac is None else self.dM_frac
        return (1 + f) * self.Gamma * P

    def deps_dP(self, P):
        return (self.eps_of_P(P) + P) / self.MR(P)


# --- TOV ---------------------------------------------------------------------------
@dataclass
class Star:
    r: np.ndarray
    m: np.ndarray
    P: np.ndarray
    nu: np.ndarray
    eps: np.ndarray
    MU: np.ndarray
    MR: np.ndarray
    eos: object

    @property
    def R(self):
        return self.r[-1]

    @property
    def M(self):
        return self.m[-1]

    @property
    def lam(self):
        return -np.log(1 - 2 * self.m / self.r)

    def interp(self, r, arr):
        return np.interp(r, self.r, arr)


def tov(eos, Pc, r0=1e-6, rmax=60.0, rtol=1e-10, npts=4000, P_stop_rel=None):
    """Integrate TOV from centre pressure Pc (km^-2).  Returns Star on a fine grid,
    with nu normalised so that e^nu = 1 - 2M/R at the surface.
    P_stop_rel: if given, the surface is placed where P = P_stop_rel*Pc (avoids the
    regular-singular surface of polytropes; the neglected mass is O(P_stop_rel^(1/Gamma)))."""
    Psurf = eos.P_surf if P_stop_rel is None else max(eos.P_surf, P_stop_rel * Pc)

    def rhs(r, y):
        m, P, nu = y
        if P <= Psurf:
            return [0.0, 0.0, 0.0]
        e = eos.eps_of_P(P)
        dnu = 2 * (m + 4 * np.pi * r**3 * P) / (r * (r - 2 * m))
        return [4 * np.pi * r**2 * e, -(e + P) * dnu / 2, dnu]

    def surf(r, y):
        return y[1] - Psurf
    surf.terminal = True
    surf.direction = -1
    ec = eos.eps_of_P(Pc)
    y0 = [4 / 3 * np.pi * r0**3 * ec, Pc, 0.0]
    sol = solve_ivp(rhs, [r0, rmax], y0, events=surf, rtol=rtol, atol=1e-30,
                    method="DOP853", dense_output=True)
    R = sol.t_events[0][0] if len(sol.t_events[0]) else sol.t[-1]
    # grid denser near the surface (where P varies rapidly)
    x = np.linspace(0, 1, npts)
    r = r0 + (R - r0) * (1 - (1 - x) ** 2)
    m, P, nu = sol.sol(r)
    P = np.maximum(P, Psurf)
    M = m[-1]
    nu = nu - nu[-1] + np.log(1 - 2 * M / R)
    return Star(r=r, m=m, P=P, nu=nu, eps=eos.eps_of_P(P), MU=eos.MU(P), MR=eos.MR(P), eos=eos)


# --- background coefficient helper -------------------------------------------------
class _Bg:
    """Fast interpolation of background quantities on the star grid."""

    def __init__(self, st: Star):
        self.st = st
        r = st.r
        self.r = r
        self.m = st.m
        self.P = st.P
        self.eps = st.eps
        self.nu = st.nu
        self.lam = st.lam
        self.dPdr = -(st.eps + st.P) * (st.m + 4 * np.pi * r**3 * st.P) / (r * (r - 2 * st.m))
        self.dnudr = -2 * self.dPdr / (st.eps + st.P)
        self.dlamdr = 8 * np.pi * r * np.exp(self.lam) * (st.eps + st.P) - self.dnudr
        self.depsdr = st.eos.deps_dP(st.P) * self.dPdr
        self.MU = st.MU
        self.MR = st.MR

    def at(self, r, *names):
        return [np.interp(r, self.r, getattr(self, n)) for n in names]


def debye_modulus(MR, MU, omega_loc, taus=None, weights=None):
    """Complex modulus for a sum of Debye channels: M = MR + sum_i dM_i i w tau_i/(1+i w tau_i).
    weights: fractions of dM in each channel (sum to 1).  taus=None -> frozen (MU)."""
    if taus is None:
        return MU + 0j
    taus = np.atleast_1d(taus)
    weights = np.ones_like(taus) / len(taus) if weights is None else np.atleast_1d(weights)
    dM = MU - MR
    s = 0j
    for t, wgt in zip(taus, weights):
        z = 1j * omega_loc * t
        s = s + wgt * z / (1 + z)
    return MR + dM * s


# --- radial modes -------------------------------------------------------------------
class RadialProblem:
    """GR radial pulsations.  modulus: 'U' (frozen), 'R' (equilibrium) or a callable
    M(r, omega_complex, bg) returning the complex modulus at radius r."""

    def __init__(self, st: Star, modulus="U"):
        self.st = st
        self.bg = _Bg(st)
        self.modulus = modulus

    def M_at(self, r, w):
        if self.modulus == "U":
            return np.interp(r, self.bg.r, self.bg.MU)
        if self.modulus == "R":
            return np.interp(r, self.bg.r, self.bg.MR)
        return self.modulus(r, w, self.bg)

    def rhs(self, r, y, w):
        xi, DP = y
        b = self.bg
        P, e, lam, nu, dP = b.at(r, "P", "eps", "lam", "nu", "dPdr")
        M = self.M_at(r, w)
        h = e + P
        el = np.exp(lam)
        dxi = -(3 * xi + DP / M) / r - dP * xi / h
        dDP = xi * (w**2 * np.exp(lam - nu) * h * r - 4 * dP + dP**2 * r / h - 8 * np.pi * el * h * P * r) \
            + DP * (dP / h - 4 * np.pi * h * r * el)
        return [dxi, dDP]

    def shoot(self, w, full=False, rtol=1e-8):
        b = self.bg
        r0 = b.r[0]
        Mc = self.M_at(r0, w)
        y0 = np.array([1.0 + 0j, -3 * Mc], dtype=complex)
        sol = solve_ivp(self.rhs, [r0, b.r[-1]], y0, args=(w,), rtol=rtol, atol=1e-14,
                        method="DOP853", dense_output=full)
        val = sol.y[1, -1] / (3 * abs(Mc))
        return (val, sol) if full else val

    def find_real(self, w_lo, w_hi, n=120):
        """Real roots in [w_lo, w_hi] for a real (non-dissipative) modulus."""
        ws = np.linspace(w_lo, w_hi, n)
        f = np.array([self.shoot(w).real for w in ws])
        roots = []
        for i in range(n - 1):
            if f[i] * f[i + 1] < 0:
                roots.append(brentq(lambda w: self.shoot(w).real, ws[i], ws[i + 1], xtol=1e-13))
        return roots

    def eigfun(self, w, ngrid=3000):
        val, sol = self.shoot(w, full=True)
        r = np.linspace(self.bg.r[0], self.bg.r[-1], ngrid)
        xi, DP = sol.sol(r)
        return r, xi, DP


def complex_root(f, w0, dw=1e-4, tol=1e-12, maxit=60):
    """Secant iteration in the complex plane."""
    w1 = w0 * (1 + dw) + 1e-6j * abs(w0)
    f0, f1 = f(w0), f(w1)
    for _ in range(maxit):
        if f1 == f0:
            break
        w2 = w1 - f1 * (w1 - w0) / (f1 - f0)
        w0, f0 = w1, f1
        w1, f1 = w2, f(w2)
        if abs(w1 - w0) < tol * abs(w1):
            return w1
    return w1


def radial_bound(st: Star, w, r, xi, DP, modulus_for_theta):
    """GR mode-level bound (first order in the modulus defect):
        Q^-1 <= (1/2) int e^{(lam+nu)/2} dM theta^2 r^2 dr / (w^2 int e^{(3lam-nu)/2}(eps+P) xi_r^2 r^2 dr)
    with theta = -DP/M (M the real modulus used for the eigenfunction) and xi_r = r xi.
    Also returns the compressional fraction Fc = int e^{(lam+nu)/2} M theta^2 r^2 / (w^2 K)."""
    b = _Bg(st)
    P, e, lam, nu, MU, MR = (np.interp(r, b.r, getattr(b, k)) for k in ("P", "eps", "lam", "nu", "MU", "MR"))
    M = MU if modulus_for_theta == "U" else MR
    th = np.real(-DP / M)
    xr = np.real(xi) * r
    K = np.trapezoid(np.exp((3 * lam - nu) / 2) * (e + P) * xr**2 * r**2, r)
    D = np.trapezoid(np.exp((lam + nu) / 2) * (MU - MR) * th**2 * r**2, r)
    E = np.trapezoid(np.exp((lam + nu) / 2) * M * th**2 * r**2, r)
    w2 = np.real(w)**2
    # local tangent bound: Im M <= q_loc Re M, q_loc = dM/(2 sqrt(MR MU)); Q^-1 <= int q_loc ReM th^2 / (w^2 K)
    qloc = (MU - MR) / (2 * np.sqrt(MR * MU))
    Dt = np.trapezoid(np.exp((lam + nu) / 2) * qloc * M * th**2 * r**2, r)
    return dict(Qinv_bound=0.5 * D / (w2 * K), Fc=E / (w2 * K), Qinv_bound_tan=Dt / (w2 * K))


# --- non-radial modes, relativistic Cowling ------------------------------------------
class CowlingProblem:
    """Relativistic Cowling approximation for polar modes of degree l.
    Unknowns y = (xi^r / r^{l-1}, deltaP / r^l) are avoided; we integrate (xi^r, dP) directly
    from r0 with the regular series xi^r = r^{l-1}, V = r^l / l  (so dP from V)."""

    def __init__(self, st: Star, l=2, modulus="U"):
        self.st = st
        self.l = l
        self.bg = _Bg(st)
        self.modulus = modulus

    def M_at(self, r, w):
        if self.modulus == "U":
            return np.interp(r, self.bg.r, self.bg.MU)
        if self.modulus == "R":
            return np.interp(r, self.bg.r, self.bg.MR)
        return self.modulus(r, w, self.bg)

    def rhs(self, r, y, w):
        xr, dP = y
        l = self.l
        P, e, lam, nu, dPr, dnu, dlam, depr = self.bg.at(r, "P", "eps", "lam", "nu", "dPdr", "dnudr", "dlamdr", "depsdr")
        M = self.M_at(r, w)
        h = e + P
        V = dP * np.exp(nu) / (w**2 * h)
        DP = dP + dPr * xr
        th = -DP / M
        dxr = -(2 / r + dlam / 2) * xr + th + l * (l + 1) * V / r**2
        de = -h * th - depr * xr
        ddP = w**2 * np.exp(lam - nu) * h * xr - dnu / 2 * (de + dP)
        return [dxr, ddP]

    def shoot(self, w, full=False, rtol=1e-8):
        b = self.bg
        l = self.l
        r0 = b.r[0] if b.r[0] > 1e-4 else 1e-4
        P, e, nu = b.at(r0, "P", "eps", "nu")
        xr0 = r0 ** (l - 1)
        V0 = r0**l / l
        dP0 = w**2 * np.exp(-nu) * (e + P) * V0
        sol = solve_ivp(self.rhs, [r0, b.r[-1]], np.array([xr0 + 0j, dP0 + 0j]), args=(w,),
                        rtol=rtol, atol=1e-30, method="DOP853", dense_output=full)
        xr, dP = sol.y[:, -1]
        Ps, es, hs = b.P[-1], b.eps[-1], b.eps[-1] + b.P[-1]
        DP = dP + b.dPdr[-1] * xr
        scale = abs(b.dPdr[-1] * xr) + abs(dP)
        val = DP / scale
        return (val, sol) if full else val

    def eigfun(self, w, ngrid=3000):
        val, sol = self.shoot(w, full=True)
        r0 = sol.t[0]
        r = np.linspace(r0, self.bg.r[-1], ngrid)
        xr, dP = sol.sol(r)
        return r, xr, dP


def cowling_bound(st: Star, l, w, r, xr, dP, modulus_for_theta="U"):
    """Cowling mode-level bound with energy weights
       kinetic  K = int (eps+P) e^{(lam-nu)/2} [e^lam xr^2 + l(l+1) V^2 / r^2] r^2 dr
       dissip.  D = int e^{(lam+nu)/2} dM theta^2 r^2 dr ;  Q^-1 <= D / (2 w^2 K)."""
    b = _Bg(st)
    P, e, lam, nu, dPr, MU, MR, dlam = (np.interp(r, b.r, getattr(b, k)) for k in
                                        ("P", "eps", "lam", "nu", "dPdr", "MU", "MR", "dlamdr"))
    M = MU if modulus_for_theta == "U" else MR
    h = e + P
    w2 = np.real(w)**2
    V = np.real(dP) * np.exp(nu) / (w2 * h)
    th = -np.real(dP + dPr * xr) / M
    xr = np.real(xr)
    K = np.trapezoid(h * np.exp((lam - nu) / 2) * (np.exp(lam) * xr**2 + l * (l + 1) * V**2 / r**2) * r**2, r)
    D = np.trapezoid(np.exp((lam + nu) / 2) * (MU - MR) * th**2 * r**2, r)
    E = np.trapezoid(np.exp((lam + nu) / 2) * M * th**2 * r**2, r)
    qloc = (MU - MR) / (2 * np.sqrt(MR * MU))
    Dt = np.trapezoid(np.exp((lam + nu) / 2) * qloc * M * th**2 * r**2, r)
    return dict(Qinv_bound=0.5 * D / (w2 * K), Fc=E / (w2 * K), Qinv_bound_tan=Dt / (w2 * K))


def scan_roots(f, ws):
    vals = np.array([np.real(f(w)) for w in ws])
    out = []
    for i in range(len(ws) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
            out.append(brentq(lambda w: np.real(f(w)), ws[i], ws[i + 1], xtol=1e-13))
    return out
