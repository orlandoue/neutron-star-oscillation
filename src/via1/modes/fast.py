"""Vectorised fixed-grid RK4 shooting for GR radial and relativistic-Cowling modes.

Same equations as `core.py` (see its docstring); integrates many (complex) trial
frequencies at once on the background grid.  The star grid has an odd number of points;
RK4 steps go from node 2i to 2i+2 using node 2i+1 as the midpoint, so no interpolation
of the background is needed.  Validated against the adaptive solver in core.py
(tests/test_modes.py).

Modulus specification `mod`:
    "U" | "R"                 real frozen / equilibrium modulus
    ("debye", taus, weights)  complex M(omega_loc) = MR + dM sum_i w_i z_i/(1+z_i),
                              z_i = i omega_loc tau_i, omega_loc = omega e^{-nu/2} (local frequency).
    callable(bg, w_array) -> array (Ngrid, Nw) complex
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .core import Star, MSUN_KM, freq_kHz, tov


class Background:
    def __init__(self, st: Star):
        r = st.r
        if len(r) % 2 == 0:
            raise ValueError("star grid must have an odd number of points")
        self.r = r
        self.m = st.m
        self.P = st.P
        self.eps = st.eps
        self.h = st.eps + st.P
        self.nu = st.nu
        self.lam = -np.log(1 - 2 * st.m / r)
        self.dPdr = -self.h * (st.m + 4 * np.pi * r**3 * st.P) / (r * (r - 2 * st.m))
        self.dnudr = -2 * self.dPdr / self.h
        self.dlamdr = 8 * np.pi * r * np.exp(self.lam) * self.h - self.dnudr
        self.depsdr = st.eos.deps_dP(st.P) * self.dPdr
        self.MU = st.MU
        self.MR = st.MR
        self.st = st


def modulus_array(bg: Background, mod, w):
    """Return M with shape (Ngrid, Nw)."""
    w = np.atleast_1d(w)
    if isinstance(mod, str):
        M = bg.MU if mod == "U" else bg.MR
        return np.repeat(M[:, None], len(w), axis=1).astype(complex)
    if callable(mod):
        return mod(bg, w)
    kind, taus, weights = mod
    assert kind == "debye"
    taus = np.atleast_1d(taus)
    weights = np.ones(len(taus)) / len(taus) if weights is None else np.atleast_1d(weights)
    wl = w[None, :] * np.exp(-bg.nu / 2)[:, None]
    s = 0j
    for t, q in zip(taus, weights):
        z = 1j * wl * t
        s = s + q * z / (1 + z)
    return bg.MR[:, None] + (bg.MU - bg.MR)[:, None] * s


def _rk4(f, r, y0):
    """Integrate y' = f(j, r_j, y) on grid r (odd length); j indexes grid points.
    Returns y at every even node (shape (Nnodes, ...))."""
    n = (len(r) - 1) // 2
    ys = np.empty((n + 1,) + y0.shape, dtype=complex)
    y = y0.astype(complex)
    ys[0] = y
    for i in range(n):
        j0, j1, j2 = 2 * i, 2 * i + 1, 2 * i + 2
        hstep = r[j2] - r[j0]
        k1 = f(j0, y)
        k2 = f(j1, y + 0.5 * hstep * k1)
        k3 = f(j1, y + 0.5 * hstep * k2)
        k4 = f(j2, y + hstep * k3)
        y = y + hstep / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys[i + 1] = y
    return ys


def radial_shoot(bg: Background, w, mod="U", return_sol=False):
    """Surface residual DP(R)/(3|M_c|) for trial frequencies w (array)."""
    w = np.atleast_1d(np.asarray(w, dtype=complex))
    M = modulus_array(bg, mod, w)
    r, P, h, lam, nu, dP = bg.r, bg.P, bg.h, bg.lam, bg.nu, bg.dPdr
    el = np.exp(lam)
    A1 = -dP / h
    B1 = np.exp(lam - nu) * h * r
    B2 = -4 * dP + dP**2 * r / h - 8 * np.pi * el * h * P * r
    C2 = dP / h - 4 * np.pi * h * r * el
    w2 = w**2

    def f(j, y):
        xi, DP = y
        dxi = -(3 * xi + DP / M[j]) / r[j] + A1[j] * xi
        dDP = xi * (w2 * B1[j] + B2[j]) + DP * C2[j]
        return np.array([dxi, dDP])

    y0 = np.array([np.ones_like(w), -3 * M[0]])
    ys = _rk4(f, r, y0)
    val = ys[-1, 1] / (3 * np.abs(M[0]))
    if return_sol:
        return val, r[::2], ys, M[::2]
    return val


def cowling_shoot(bg: Background, w, l=2, mod="U", return_sol=False):
    w = np.atleast_1d(np.asarray(w, dtype=complex))
    M = modulus_array(bg, mod, w)
    r, h, lam, nu = bg.r, bg.h, bg.lam, bg.nu
    dPr, dnu, dlam, depr = bg.dPdr, bg.dnudr, bg.dlamdr, bg.depsdr
    ell = l * (l + 1)
    w2 = w**2
    enu, elnu = np.exp(nu), np.exp(lam - nu)

    def f(j, y):
        xr, dP = y
        V = dP * enu[j] / (w2 * h[j])
        th = -(dP + dPr[j] * xr) / M[j]
        dxr = -(2 / r[j] + dlam[j] / 2) * xr + th + ell * V / r[j] ** 2
        de = -h[j] * th - depr[j] * xr
        ddP = w2 * elnu[j] * h[j] * xr - dnu[j] / 2 * (de + dP)
        return np.array([dxr, ddP])

    r0 = r[0]
    y0 = np.array([np.full_like(w, r0 ** (l - 1)), w2 * np.exp(-nu[0]) * h[0] * r0**l / l])
    ys = _rk4(f, r, y0)
    xr, dP = ys[-1]
    DP = dP + dPr[-1] * xr
    val = DP / (np.abs(dPr[-1] * xr) + np.abs(dP))
    if return_sol:
        return val, r[::2], ys, M[::2]
    return val


def real_roots(fun, ws):
    """Sign changes of Re fun on grid ws, refined with brentq."""
    v = np.real(fun(ws))
    out = []
    for i in range(len(ws) - 1):
        if np.isfinite(v[i]) and np.isfinite(v[i + 1]) and v[i] * v[i + 1] < 0:
            g = lambda x: float(np.real(fun(np.array([x]))[0]))
            out.append(brentq(g, ws[i], ws[i + 1], xtol=1e-14, rtol=1e-12))
    return out


def complex_root(fun, w0, tol=1e-11, maxit=50):
    """Secant method on the complex residual fun(w)."""
    g = lambda x: complex(fun(np.array([x]))[0])
    a, b = complex(w0), complex(w0) * (1 + 1e-5) + 1e-7j * abs(w0)
    fa, fb = g(a), g(b)
    for _ in range(maxit):
        if fb == fa:
            break
        c = b - fb * (b - a) / (fb - fa)
        a, fa, b, fb = b, fb, c, g(c)
        if abs(b - a) < tol * abs(b):
            break
    return b


# --- mode-level bound integrals ------------------------------------------------------
def radial_integrals(bg: Background, w, mod="U"):
    """Eigenfunction of the (real) problem at frequency w and the GR bound integrals.
    Weights from Chandrasekhar's variational principle (see paper/proofs/mode_bound_GR.tex):
       K  = int e^{(3lam-nu)/2} (eps+P) xi_r^2 r^2 dr          (xi_r = r xi)
       D  = int e^{(lam+nu)/2} dM theta^2 r^2 dr,   theta = -DP/M
       Q^-1 <= D / (2 w^2 K)."""
    _, rr, ys, M = radial_shoot(bg, np.array([w]), mod, return_sol=True)
    sl = slice(None, None, 2)
    xi, DP = np.real(ys[:, 0, 0]), np.real(ys[:, 1, 0])
    Mr = np.real(M[:, 0])
    th = -DP / Mr
    lam, nu, h, MU, MR = bg.lam[sl], bg.nu[sl], bg.h[sl], bg.MU[sl], bg.MR[sl]
    K = np.trapezoid(np.exp((3 * lam - nu) / 2) * h * (rr * xi) ** 2 * rr**2, rr)
    wD = np.exp((lam + nu) / 2) * th**2 * rr**2
    D = np.trapezoid(wD * (MU - MR), rr)
    E = np.trapezoid(wD * Mr, rr)
    q = (MU - MR) / (2 * np.sqrt(MU * MR))
    Dt = np.trapezoid(wD * q * Mr, rr)
    w2 = np.real(w) ** 2
    return dict(Qinv_bound=0.5 * D / (w2 * K), Qinv_bound_tan=Dt / (w2 * K), Fc=E / (w2 * K),
                r=rr, xi=xi, theta=th)


def cowling_integrals(bg: Background, w, l=2, mod="U"):
    """Kinetic  K = int (eps+P) e^{(lam-nu)/2} [e^lam xr^2 + l(l+1) V^2/r^2] r^2 dr,
    dissipation D = int e^{(lam+nu)/2} dM theta^2 r^2 dr ;  Q^-1 <= D/(2 w^2 K)."""
    _, rr, ys, M = cowling_shoot(bg, np.array([w]), l, mod, return_sol=True)
    sl = slice(None, None, 2)
    xr, dP = np.real(ys[:, 0, 0]), np.real(ys[:, 1, 0])
    Mr = np.real(M[:, 0])
    lam, nu, h, MU, MR, dPr = bg.lam[sl], bg.nu[sl], bg.h[sl], bg.MU[sl], bg.MR[sl], bg.dPdr[sl]
    w2 = np.real(w) ** 2
    V = dP * np.exp(nu) / (w2 * h)
    th = -(dP + dPr * xr) / Mr
    K = np.trapezoid(h * np.exp((lam - nu) / 2) * (np.exp(lam) * xr**2 + l * (l + 1) * V**2 / rr**2) * rr**2, rr)
    wD = np.exp((lam + nu) / 2) * th**2 * rr**2
    D = np.trapezoid(wD * (MU - MR), rr)
    E = np.trapezoid(wD * Mr, rr)
    q = (MU - MR) / (2 * np.sqrt(MU * MR))
    Dt = np.trapezoid(wD * q * Mr, rr)
    return dict(Qinv_bound=0.5 * D / (w2 * K), Qinv_bound_tan=Dt / (w2 * K), Fc=E / (w2 * K),
                r=rr, xr=xr, V=V, theta=th)


def make_star(eos, Pc, npts=6001, P_stop_rel=1e-10):
    if npts % 2 == 0:
        npts += 1
    return tov(eos, Pc, npts=npts, P_stop_rel=P_stop_rel)
