"""Ideal Fermi gases (vectorised numpy), relativistic with antiparticles and nonrelativistic.

All quantities in MeV / fm units (see constants.py).  Finite-T integrals use Gauss-Legendre
quadrature on momentum segments whose break points follow the Fermi edge (E = mu, mu +- 8T),
so the results are smooth (analytic) functions of (mu, m, T); this matters because the
susceptibilities are obtained by finite differences of these outputs.

Relativistic gas (particle + antiparticle, degeneracy g):
    n   = g/(2 pi^2) Int k^2 [f(E-mu) - f(E+mu)] dk
    P   = g/(6 pi^2) Int k^4/E [f(E-mu) + f(E+mu)] dk
    eps = g/(2 pi^2) Int k^2 E [f + fbar] dk              (includes rest mass)
    s   = g/(2 pi^2) Int k^2 [sigma(f) + sigma(fbar)] dk,  sigma(f) = -f ln f - (1-f) ln(1-f)
    nS  = g/(2 pi^2) Int k^2 m/E [f + fbar] dk             (scalar density)
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from .constants import HBARC, PI2

_NGL = 40
_XG, _WG = np.polynomial.legendre.leggauss(_NGL)
_C_EDGE = 8.0
_C_TAIL = 70.0


def _sigma_from_x(x):
    """Entropy kernel -f ln f -(1-f) ln(1-f) with f = 1/(1+e^x), computed stably."""
    ax = np.abs(x)
    # sigma = ln(1+e^{-|x|}) + |x| e^{-|x|}/(1+e^{-|x|})
    e = np.exp(-ax)
    return np.log1p(e) + ax * e / (1.0 + e)


def _segments_rel(mu, m, T):
    """Momentum break points (shape (...,6)) for the relativistic integrals."""
    mu = np.asarray(mu, float); m = np.asarray(m, float); T = np.asarray(T, float)
    am = np.abs(mu)
    Eb = np.stack([np.maximum(m, am - _C_EDGE * T), np.maximum(m, am), np.maximum(m, am + _C_EDGE * T),
                   np.maximum(m, am + _C_TAIL * T), m + _C_TAIL * T], axis=-1)
    Eb = np.sort(Eb, axis=-1)
    kb = np.sqrt(np.maximum(Eb ** 2 - m[..., None] ** 2, 0.0))
    z = np.zeros(kb.shape[:-1] + (1,))
    return np.concatenate([z, kb], axis=-1)


def rfg(mu, m, T, g=2.0, want_deriv=False):
    """Relativistic ideal Fermi gas with antiparticles.

    mu, m, T in MeV (broadcastable arrays). Returns dict n [fm^-3], P, eps [MeV fm^-3],
    s [fm^-3], ns [fm^-3] (scalar density) and, if want_deriv, dn/dmu [fm^-3 MeV^-1].
    T = 0 uses closed forms (antiparticles absent, mu >= 0 assumed meaningful).
    """
    mu, m, T = np.broadcast_arrays(np.asarray(mu, float), np.asarray(m, float), np.asarray(T, float))
    out = {}
    if np.all(T == 0):
        return _rfg_T0(mu, m, g, want_deriv)
    if np.any(T == 0):
        raise ValueError("mixed T=0 / T>0 arrays not supported")
    kb = _segments_rel(mu, m, T)                           # (...,6)
    a = kb[..., :-1]; b = kb[..., 1:]                      # (...,5)
    half = 0.5 * (b - a)
    k = (0.5 * (a + b))[..., None] + half[..., None] * _XG  # (...,5,NGL)
    w = half[..., None] * _WG
    mm = m[..., None, None]; TT = T[..., None, None]; uu = mu[..., None, None]
    E = np.sqrt(k ** 2 + mm ** 2)
    xp = (E - uu) / TT; xa = (E + uu) / TT
    f = expit(-xp); fa = expit(-xa)
    k2 = k ** 2
    pref = g / (2 * PI2) / HBARC ** 3
    S = lambda arr: np.sum(arr * w, axis=(-2, -1))
    out["n"] = pref * S(k2 * (f - fa))
    out["P"] = pref / 3.0 * S(k2 * k2 / E * (f + fa))
    out["eps"] = pref * S(k2 * E * (f + fa))
    out["s"] = pref * S(k2 * (_sigma_from_x(xp) + _sigma_from_x(xa)))
    out["ns"] = pref * S(k2 * mm / E * (f + fa))
    if want_deriv:
        out["dndmu"] = pref * S(k2 * (f * (1 - f) + fa * (1 - fa))) / T
    return out


def _rfg_T0(mu, m, g, want_deriv):
    kf = np.sqrt(np.maximum(mu ** 2 - m ** 2, 0.0))
    EF = np.sqrt(kf ** 2 + m ** 2)
    t = np.where(m > 0, kf / np.where(m > 0, m, 1.0), 0.0)
    pref = g / (2 * PI2) / HBARC ** 3
    n = pref * kf ** 3 / 3.0
    # eps = pref * Int_0^kf k^2 E dk ; P = pref/3 Int k^4/E dk
    L = np.where(m > 0, np.log(np.where(m > 0, (kf + EF) / np.where(m > 0, m, 1.0), 1.0)), 0.0)
    eps = pref * (kf * EF ** 3 / 4 - m ** 2 * kf * EF / 8 - m ** 4 * L / 8)
    P = pref / 3.0 * (kf ** 3 * EF / 4 - 3 * m ** 2 * kf * EF / 8 + 3 * m ** 4 * L / 8)
    ns = pref * m * (kf * EF / 2 - m ** 2 * L / 2)
    out = dict(n=n, P=P, eps=eps, s=np.zeros_like(n), ns=ns)
    if want_deriv:
        out["dndmu"] = pref * kf * EF
    return out


def rfg_mu_from_n(n, m, T, g=2.0, mu0=None, tol=1e-14, maxit=100):
    """Invert n(mu) for the relativistic gas (net density n, may be negative at T>0)."""
    n, m, T = np.broadcast_arrays(np.asarray(n, float), np.asarray(m, float), np.asarray(T, float))
    pref = g / (6 * PI2) / HBARC ** 3
    if np.all(T == 0):
        kf = (np.maximum(n, 0) / pref) ** (1 / 3)
        return np.sqrt(kf ** 2 + m ** 2)
    # initial guess: T=0 value (works for degenerate) blended with Boltzmann for dilute
    kf = (np.abs(n) / pref) ** (1 / 3)
    mu = np.sign(n) * np.sqrt(kf ** 2 + m ** 2) if mu0 is None else np.array(mu0, float)
    lo = np.full_like(mu, -1e4); hi = np.full_like(mu, 1e4)
    for _ in range(maxit):
        r = rfg(mu, m, T, g, want_deriv=True)
        F = r["n"] - n
        lo = np.where(F < 0, mu, lo); hi = np.where(F > 0, mu, hi)
        step = F / np.maximum(r["dndmu"], 1e-300)
        mun = mu - step
        bad = (mun <= lo) | (mun >= hi) | ~np.isfinite(mun)
        mun = np.where(bad, 0.5 * (lo + hi), mun)
        if np.all(np.abs(mun - mu) <= tol * (np.abs(mu) + T + 1.0)):
            mu = mun; break
        mu = mun
    return mu


# ---------------- massless fermions (neutrinos): closed forms ----------------
def massless(mu, T, g=1.0):
    """Massless fermion + antifermion gas, exact closed forms (g = 1 for nu_e)."""
    mu = np.asarray(mu, float); T = np.asarray(T, float)
    h3 = HBARC ** 3
    P = g * (7 * PI2 * T ** 4 / 360 + mu ** 2 * T ** 2 / 12 + mu ** 4 / (24 * PI2)) / h3
    n = g * (mu * T ** 2 / 6 + mu ** 3 / (6 * PI2)) / h3
    s = g * (7 * PI2 * T ** 3 / 90 + mu ** 2 * T / 6) / h3
    eps = 3 * P
    return dict(n=n, P=P, eps=eps, s=s)


def massless_mu_from_n(n, T, g=1.0):
    """Real root of mu^3 + pi^2 T^2 mu - 6 pi^2 n hbarc^3/g = 0 (Cardano; monotone)."""
    n = np.asarray(n, float); T = np.asarray(T, float)
    p = PI2 * T ** 2
    q = -6 * PI2 * n * HBARC ** 3 / g
    D = np.sqrt((q / 2) ** 2 + (p / 3) ** 3)
    return np.cbrt(-q / 2 + D) + np.cbrt(-q / 2 - D)


# ---------------- nonrelativistic Fermi integrals ----------------
def _segments_nr(eta):
    eta = np.asarray(eta, float)
    xb = np.stack([np.maximum(0, eta - _C_EDGE), np.maximum(0, eta), np.maximum(0, eta + _C_EDGE),
                   np.maximum(0, eta + _C_TAIL), np.full_like(eta, _C_TAIL)], axis=-1)
    xb = np.sort(xb, axis=-1)
    tb = np.sqrt(xb)
    z = np.zeros(tb.shape[:-1] + (1,))
    return np.concatenate([z, tb], axis=-1)


def fermi_nr(eta):
    """F_{1/2}, F_{3/2} (complete Fermi-Dirac integrals, no 1/Gamma normalisation),
    the entropy integral S = Int x^{1/2} sigma(f) dx and dF_{1/2}/deta, via x = t^2."""
    eta = np.asarray(eta, float)
    tb = _segments_nr(eta)
    a = tb[..., :-1]; b = tb[..., 1:]
    half = 0.5 * (b - a)
    t = (0.5 * (a + b))[..., None] + half[..., None] * _XG
    w = half[..., None] * _WG
    x = t ** 2
    y = x - eta[..., None, None]
    f = expit(-y)
    S = lambda arr: np.sum(arr * w, axis=(-2, -1))
    F12 = S(2 * t ** 2 * f)
    F32 = S(2 * t ** 4 * f)
    Sig = S(2 * t ** 2 * _sigma_from_x(y))
    dF12 = S(2 * t ** 2 * f * (1 - f))
    return F12, F32, Sig, dF12


def eta_from_F12(F, tol=1e-14, maxit=100):
    """Invert F_{1/2}(eta) = F (F > 0)."""
    F = np.asarray(F, float)
    # initial guess: degenerate (2/3 eta^{3/2}) or Boltzmann (sqrt(pi)/2 e^eta)
    eta = np.where(F > 2.0, (1.5 * F) ** (2 / 3), np.log(np.maximum(F, 1e-300) / (np.sqrt(np.pi) / 2)))
    for _ in range(maxit):
        F12, _, _, d = fermi_nr(eta)
        step = (F12 - F) / d
        step = np.clip(step, -5, 5)
        eta = eta - step
        if np.all(np.abs(step) < tol * (1 + np.abs(eta))):
            break
    return eta


def rfg_derivs(mu, m, T, g=2.0):
    """Exact (quadrature) susceptibilities of the relativistic gas with antiparticles at fixed (mu, T), T > 0:
    chi = dn/dmu|_T, a = dn/dT|_mu = ds/dmu|_T (Maxwell), c = ds/dT|_mu ; plus n, s.  Same quadrature as rfg."""
    mu, m, T = np.broadcast_arrays(np.asarray(mu, float), np.asarray(m, float), np.asarray(T, float))
    kb = _segments_rel(mu, m, T)
    a_ = kb[..., :-1]; b_ = kb[..., 1:]
    half = 0.5 * (b_ - a_)
    k = (0.5 * (a_ + b_))[..., None] + half[..., None] * _XG
    w = half[..., None] * _WG
    mm = m[..., None, None]; TT = T[..., None, None]; uu = mu[..., None, None]
    E = np.sqrt(k ** 2 + mm ** 2)
    xp = (E - uu) / TT; xa = (E + uu) / TT
    f = expit(-xp); fa = expit(-xa)
    gp = f * (1 - f); ga = fa * (1 - fa)
    k2 = k ** 2
    pref = g / (2 * PI2) / HBARC ** 3
    S = lambda arr: np.sum(arr * w, axis=(-2, -1))
    return dict(n=pref * S(k2 * (f - fa)), s=pref * S(k2 * (_sigma_from_x(xp) + _sigma_from_x(xa))),
                chi=pref * S(k2 * (gp + ga)) / T, a=pref * S(k2 * (xp * gp - xa * ga)) / T,
                c=pref * S(k2 * (xp ** 2 * gp + xa ** 2 * ga)) / T)


def massless_derivs(mu, T, g=1.0):
    """Closed-form chi, a, c, n, s for the massless fermion + antifermion gas."""
    mu = np.asarray(mu, float); T = np.asarray(T, float)
    h3 = HBARC ** 3
    return dict(n=g * (mu * T ** 2 / 6 + mu ** 3 / (6 * PI2)) / h3, s=g * (7 * PI2 * T ** 3 / 90 + mu ** 2 * T / 6) / h3,
                chi=g * (T ** 2 / 6 + mu ** 2 / (2 * PI2)) / h3, a=g * mu * T / 3 / h3,
                c=g * (7 * PI2 * T ** 2 / 30 + mu ** 2 / 6) / h3)
