"""Sharpness of the geometric ceiling 8/pi (Proposition geom, thmB.tex).

Dimensionless one-zone model (a = b = A = omega = 1, Delta M = 1): s = sin(theta),
dy/dtheta = -gamma_n(theta) (y - s), W = -oint y s' dtheta, ceiling W <= 4 (= (8/pi) W_lin).

Admissible rate: R_n(u, theta) = gamma_n(theta) u with the state-dependent prefactor
    gamma_n = eps_n + Gamma_n * 1{|s(theta)| >= cos(delta_n)},
    delta_n = 1/n, Gamma_n = n^2, eps_n = 1/n^2,
i.e. fast relaxation only in windows of half-width delta_n around the turning points
(a prefactor that depends on s only and is non-monotone in s).  R_n(v, t) v > 0 for v != 0.

Proven error estimate (thmB.tex, Proposition 'sharp'):
    0 <= 4 - W_n <= 8 exp(-2 delta Gamma) + 6 delta^2 + 8 pi eps.

`W_exact` evaluates the unique periodic orbit in closed form (piecewise-constant gamma:
explicit exponential solution on each piece, affine Poincare map), in mpmath precision.
"""
from __future__ import annotations

import mpmath as mp
import numpy as np


def params(n, eps_pow=2, Gamma_pow=2):
    return 1.0 / n, float(n) ** Gamma_pow, float(n) ** (-eps_pow)


def gamma_n(theta, n, **kw):
    d, G, e = params(n, **kw)
    return e + G * (np.abs(np.sin(theta)) >= np.cos(d))


def error_bound(n, **kw):
    d, G, e = params(n, **kw)
    return 8.0 * np.exp(-2.0 * d * G) + 6.0 * d * d + 8.0 * np.pi * e


def _pieces(d, G, e):
    pi = mp.pi
    a0 = pi / 2 - d
    return [(a0, pi / 2 + d, G + e), (pi / 2 + d, 3 * pi / 2 - d, e),
            (3 * pi / 2 - d, 3 * pi / 2 + d, G + e), (3 * pi / 2 + d, 5 * pi / 2 - d, e)]


def _piece(y0, a, b, g):
    """Exact solution of y' = -g (y - sin) on [a, b] from y(a) = y0.
    Returns y(b) and int_a^b y cos dtheta."""
    c1 = g * g / (1 + g * g); c2 = g / (1 + g * g)
    yp = lambda t: c1 * mp.sin(t) - c2 * mp.cos(t)
    C = y0 - yp(a)
    yb = yp(b) + C * mp.exp(-g * (b - a))
    Ip = c1 * (mp.sin(b) ** 2 - mp.sin(a) ** 2) / 2 - c2 * ((b - a) / 2 + (mp.sin(2 * b) - mp.sin(2 * a)) / 4)
    # int_a^b e^{-g (t - a)} cos t dt = Re[ (e^{(i - g) t + g a}) / (i - g) ]_a^b
    z = mp.mpc(-g, 1)
    Ie = mp.re((mp.exp(z * b + g * a) - mp.exp(z * a + g * a)) / z)
    return yb, Ip + C * Ie


def W_exact(n, dps=40, **kw):
    """Work per cycle on the unique periodic orbit (closed form). Returns (W, y(pi/2 - delta))."""
    with mp.workdps(dps):
        d, G, e = (mp.mpf(x) for x in params(n, **kw))
        pcs = _pieces(d, G, e)

        def run(y0):
            y = y0; I = mp.mpf(0)
            for a, b, g in pcs:
                y, Ii = _piece(y, a, b, g)
                I += Ii
            return y, I
        # the Poincare map is affine: y(2pi) = alpha y0 + beta
        yA, _ = run(mp.mpf(0)); yB, _ = run(mp.mpf(1))
        alpha = yB - yA; beta = yA
        y0 = beta / (1 - alpha)
        yT, I = run(y0)
        return -I, y0


def W_onezone(n, N=40000, **kw):
    """Same quantity from the project's implicit-trapezoid shooting solver (onezone.py)."""
    from .onezone import ratio_for_gammas, W_LIN
    mod = lambda th: gamma_n(th, n, **kw)
    r, res = ratio_for_gammas(lambda u: u, np.array([1.0]), N=N, modulation=mod)
    return float(r[0]) * W_LIN, float(res["resid"][0])
