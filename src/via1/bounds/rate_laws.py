"""Library of rate laws F(x) used in the Theorem-B scans.

Convention: the one-zone code uses u in units of b A (so |u| <~ 1).  A law is given as a
function of x = lam * u, where lam sets how nonlinear the law is at the oscillation
amplitude (e.g. lam = b A dmu'/T for Urca: the suprathermality parameter).  The rate used
is R = gamma * F(lam u) / lam (the 1/lam only rescales gamma, over which we maximise).
`lam = 0.25` reproduces the seed scripts (b = 0.25, A = 1, u_seed = 0.25 u).

`sign_ok`: whether x F(x) >= 0 (second law: reactions always drive towards equilibrium)
`monotone`: whether F is nondecreasing (needed for uniqueness/contraction of the orbit).
"""
from __future__ import annotations

import numpy as np

PI2, PI4 = np.pi ** 2, np.pi ** 4

# suprathermal Urca polynomials in xi = dmu/T (net rate ~ T^p * dmu * poly(xi))
MURCA_C = (189.0 / (367.0 * PI2), 21.0 / (367.0 * PI4), 3.0 / (1835.0 * np.pi**6))
DURCA_C = (10.0 / (17.0 * PI2), 1.0 / (17.0 * PI4))


def murca(x):
    z = x*x
    a,b,c = MURCA_C
    return x * (1 + z*(a + z*(b + z*c)))


def durca(x):
    return x * (1 + DURCA_C[0] * x ** 2 + DURCA_C[1] * x ** 4)


def powk(k):
    if k == 0:
        return lambda x: np.sign(x)
    return lambda x: np.sign(x) * np.abs(x) ** k


def deadzone(d):
    return lambda x: np.sign(x) * np.maximum(np.abs(x) - d, 0.0)


LAWS = {
    # name: (F(x), sign_ok, monotone, note)
    "linear": (lambda x: x, True, True, "subthermal"),
    "x+x^3": (lambda x: x + x ** 3, True, True, "u+50u^3 family (lam scan)"),
    "mUrca suprathermal": (murca, True, True, "Madsen/AMS polynomial, xi = lam u"),
    "dUrca suprathermal": (durca, True, True, "Madsen/AMS polynomial, xi = lam u"),
    "exp(x)-1": (np.expm1, True, True, "asymmetric, detailed-balance-like (seed exp(8u)-1 at lam=2)"),
    "1-exp(-x)": (lambda x: -np.expm1(-x), True, True, "mirror of exp(x)-1"),
    "x+30x^2+50x^3": (lambda x: x + 30 * x ** 2 + 50 * x ** 3, False, False,
                      "seed law; violates x F >= 0 for x in (-0.565,-0.035)"),
    "tanh": (np.tanh, True, True, "saturating"),
    "dead zone 0.2": (deadzone(0.2), True, True, "lam scan moves the width"),
    "dead zone 0.4": (deadzone(0.4), True, True, ""),
    "sinh": (np.sinh, True, True, "symmetric exponential"),
    "x/(1+x^2) (non-monotone)": (lambda x: x / (1 + x ** 2), True, False, "sign ok, not monotone"),
}
for _k in [0, 0.3, 0.5, 1, 2, 3, 4, 5]:
    LAWS[f"|x|^{_k} sgn x"] = (powk(_k), True, True, "homogeneous: lam irrelevant")
