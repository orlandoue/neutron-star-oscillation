"""Closed-form bounds for the one-zone model (see paper/proofs/thmB.tex).

Notation (dimensional): W = work per cycle, a, b with Delta M = a b.

* Sphere (Cauchy-Schwarz) bound, any periodic strain s(t), rate gamma(t) F(u):
      W <= (a b / 2) sqrt( oint sdot^2/gamma dt * inf_c oint gamma (s - c)^2 dt )
  For constant gamma: W <= (a b / 2) ||sdot|| ||s - sbar||   (L2 norms over one period).
  Sine: (pi/2) Delta M A^2 (Theorem B).  Multiharmonic s = sum A_k sin(k w t + phi_k):
      (pi/2) Delta M sqrt( sum A_k^2 * sum k^2 A_k^2 )  [linear Debye ceiling: (pi/2) dM sum k A_k^2].
* Wirtinger/AM-GM chain (original proof) with variable gamma:
      W <= (a b / 2) (1/2pi) oint gamma dt * oint sdot^2/gamma dt  (weaker).
* Geometric (area between frozen adiabats) bound, any rate law with sign condition:
      W <= Delta M (s_max - s_min) TV(s) / 2 ;  sine: 4 Delta M A^2  (ratio 8/pi).
"""
from __future__ import annotations

import numpy as np
from scipy.special import i0e, i1e

TWO_PI = 2.0 * np.pi


def _trap_periodic(f, h):
    return np.sum(f) * h            # rectangle rule = spectral for periodic integrands


def sphere_factor(gamma_of_theta, s=np.sin, sdot=np.cos, N=4096):
    """Ratio  [sphere bound with rate gamma(theta)] / [(pi/2) Delta M A^2] for a sine.

    gamma_of_theta: callable theta -> gamma(t) > 0 (any positive periodic function).
    Returns K2 = 2 sqrt(<sdot^2/gamma> <gamma (s - s_gamma)^2>) / <...> normalised so that
    constant gamma gives exactly 1 (for s = sin)."""
    th = np.arange(N) * TWO_PI / N
    g = gamma_of_theta(th)
    ss = s(th); sd = sdot(th)
    m1 = np.mean(sd ** 2 / g)
    c = np.sum(g * ss) / np.sum(g)
    m2 = np.mean(g * (ss - c) ** 2)
    # constant gamma, sine: m1 = 1/(2 g), m2 = g/2 -> sqrt(m1 m2) = 1/2
    return 2.0 * np.sqrt(m1 * m2)


def wirtinger_factor(gamma_of_theta, sdot=np.cos, N=4096):
    """Weaker factor K = <gamma><sdot^2/gamma>/<sdot^2> from the Wirtinger/AM-GM chain."""
    th = np.arange(N) * TWO_PI / N
    g = gamma_of_theta(th); sd = sdot(th)
    return np.mean(g) * np.mean(sd ** 2 / g) / np.mean(sd ** 2)


def sphere_factor_exp(kappa):
    """Closed form of sphere_factor for gamma = gamma0 exp(kappa sin theta) (Bessel functions):
       K2 = 2 sqrt( (I1/k) (I0 - I1/k - I1^2/I0) ).  Uses scaled Bessel functions."""
    k = np.asarray(kappa, dtype=float)
    out = np.ones_like(k)
    nz = np.abs(k) > 1e-6
    kk = np.abs(k[nz])
    # exponentially scaled: I_n(k) = e^k I_ne(k); the product is homogeneous of degree 2 in e^k
    I0, I1 = i0e(kk), i1e(kk)
    P = (I1 / kk) * (I0 - I1 / kk - I1 ** 2 / I0)
    out[nz] = 2.0 * np.sqrt(P) * np.exp(kk)   # undo the e^{-k} scaling of each factor
    return out


def wirtinger_factor_exp(kappa):
    k = np.abs(np.asarray(kappa, dtype=float))
    out = np.ones_like(k)
    nz = k > 1e-6
    kk = k[nz]
    out[nz] = 2.0 * i0e(kk) * i1e(kk) * np.exp(2 * kk) / kk  # = 2 I0 I1 / k
    return out


def multiharmonic_linear_ceiling(A, k=None):
    """Linear (Debye, any spectrum) ceiling  W <= pi sum_k k A_k^2 Im M(k w) <= (pi/2) dM sum_k k A_k^2.
    Returns sum_k k A_k^2 (the factor k: the k-th harmonic completes k cycles per fundamental period)."""
    A = np.asarray(A, float)
    k = np.arange(1, len(A) + 1) if k is None else np.asarray(k, float)
    return np.sum(k * A ** 2)


def multiharmonic_sphere(A, k=None):
    """Sphere bound in units of (pi/2) dM:  sqrt(sum A_k^2 * sum k^2 A_k^2)  (>= sum k A_k^2 by C-S)."""
    A = np.asarray(A, float)
    k = np.arange(1, len(A) + 1) if k is None else np.asarray(k, float)
    return np.sqrt(np.sum(A ** 2) * np.sum(k ** 2 * A ** 2))


def multiharmonic_wirtinger(A, k=None):
    """Wirtinger/AM-GM chain bound in units of (pi/2) dM: sum k^2 A_k^2."""
    A = np.asarray(A, float)
    k = np.arange(1, len(A) + 1) if k is None else np.asarray(k, float)
    return np.sum(k ** 2 * A ** 2)


def area_bound(s_samples):
    """Geometric bound Delta M (smax - smin) TV / 2 for samples of s over one period (Delta M=1)."""
    s = np.asarray(s_samples, float)
    tv = np.sum(np.abs(np.diff(np.append(s, s[0]))))
    return (s.max() - s.min()) * tv / 2.0


def linear_W(gamma, omega=1.0, A=1.0, dM=1.0):
    """Exact linear (Debye) work per cycle: W = pi Im M A^2, Im M = dM w tau/(1+(w tau)^2)."""
    x = omega / gamma
    return np.pi * dM * x / (1 + x ** 2) * A ** 2
