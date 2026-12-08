"""Saturation properties of a nucleon model at T = 0 (no leptons).

E/A(n, delta) - m;  S(n) = (1/2) d^2(E/A)/d delta^2 |_{delta=0}  ("curvature" symmetry energy, J = S(n0));
S_PNM(n) = E/A(n,1) - E/A(n,0) (the "PNM - SNM" difference, quoted for comparison);
L = 3 n0 S'(n0), Ksym = 9 n0^2 S''(n0), K = 9 n0^2 (E/A)''(n0), Q = 27 n0^3 (E/A)'''(n0).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar


def EA(model, n, delta):
    n = np.asarray(n, float)
    xp = 0.5 * (1 - delta)
    r = model.nucleons(n * (1 - xp), n * xp, 0.0)
    mref = 0.5 * (model.mn + model.mp)
    return r["eps"] / n - mref


def _S(model, n, h=2e-3):
    f = lambda d: EA(model, n, d)
    return 0.5 * (-f(2 * h) + 16 * f(h) - 30 * f(0.0) + 16 * f(-h) - f(-2 * h)) / (12 * h ** 2)


def saturation(model, bracket=(0.12, 0.18)):
    res = minimize_scalar(lambda n: float(EA(model, n, 0.0)), bounds=bracket, method="bounded",
                          options=dict(xatol=1e-10))
    n0 = res.x
    h = 1e-3 * n0
    e = lambda n: EA(model, n, 0.0)
    d2 = (-e(n0 + 2 * h) + 16 * e(n0 + h) - 30 * e(n0) + 16 * e(n0 - h) - e(n0 - 2 * h)) / (12 * h ** 2)
    h3 = 1e-2 * n0
    d3 = (e(n0 + 2 * h3) - 2 * e(n0 + h3) + 2 * e(n0 - h3) - e(n0 - 2 * h3)) / (2 * h3 ** 3)
    S = lambda n: _S(model, n)
    hs = 5e-3 * n0
    S1 = (-S(n0 + 2 * hs) + 8 * S(n0 + hs) - 8 * S(n0 - hs) + S(n0 - 2 * hs)) / (12 * hs)
    S2 = (-S(n0 + 2 * hs) + 16 * S(n0 + hs) - 30 * S(n0) + 16 * S(n0 - hs) - S(n0 - 2 * hs)) / (12 * hs ** 2)
    Spnm = lambda n: EA(model, n, 1.0) - EA(model, n, 0.0)
    Lp = 3 * n0 * (-Spnm(n0 + 2 * hs) + 8 * Spnm(n0 + hs) - 8 * Spnm(n0 - hs) + Spnm(n0 - 2 * hs)) / (12 * hs)
    return dict(n0=float(n0), EA=float(e(n0)), K=float(9 * n0 ** 2 * d2), Q=float(27 * n0 ** 3 * d3),
                J=float(S(n0)), L=float(3 * n0 * S1), Ksym=float(9 * n0 ** 2 * S2),
                J_pnm=float(Spnm(n0)), L_pnm=float(Lp))


def S_of_n(model, n):
    return np.array([float(_S(model, x)) for x in np.atleast_1d(n)])
