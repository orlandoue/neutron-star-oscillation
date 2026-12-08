"""convention dependence of K_2 < 1.

Theorem B' bounds the work per cycle of the one-element model (B1), p = M_U s - a y (thermodynamics linear in the
strain variable s), by
    W <= K_2[gamma] (ab/2) ||s'|| ||s - sbar||,     K_2 = [ <s'^2/gamma> min_c <gamma (s-c)^2> ]^{1/2} / (||s'|| ||s-sbar||)
(<.> = period average). For harmonic s = A sin(wt) the right-hand side is K_2 (pi/2) DeltaM A^2.

At finite amplitude the strain variable is a choice: s = dn/nbar (= n/nbar - 1) or s = ln(n/nbar) (Appendix A, Conventions).
The two definitions differ at O(A^2), the same order as the effect K_2 - 1 = -Q A^2/8 + ... certified in Corollary 1 for
gamma ∝ (1 + A sin)^Q.  This module computes, for the SAME physical cycle n(t), the ceiling factor

    R = [ <s'^2/gamma> min_c <gamma (s-c)^2> ]^{1/2} / (A_1^2 / 2)      (omega = 1),

i.e. the Theorem-B' ceiling relative to the linear peak (pi/2) DeltaM A_1^2 built with the first-harmonic amplitude A_1 of
the chosen strain variable, and its split R = K_2 * H with H = ||s'|| ||s - sbar|| / (A_1^2/2) (H >= 1, = 1 iff s harmonic).

Rigorous part (python-flint / Arb): K_2 for gamma = exp(kappa sin wt) (Eq. B5, Bessel closed form) on kappa in (0, 1.44]
(= Q A with Q <= 4.8, A <= 0.3): certified upper bound and certified K_2 > 1 on [kappa_lo, 1.44].
"""
from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------- spectral quadrature (periodic, smooth -> exponentially accurate)
def _grid(N=4096):
    t = 2 * np.pi * np.arange(N) / N
    return t


def _first_harmonic(s, t):
    a = 2 * np.mean(s * np.sin(t)); b = 2 * np.mean(s * np.cos(t))
    return float(np.hypot(a, b))


def ceiling_factor(s, sdot, gamma, t):
    """R, K_2, H and A_1 for samples of s(t), s'(t), gamma(t) on the uniform grid t (omega = 1)."""
    g = gamma / np.mean(gamma)
    X = np.mean(sdot ** 2 / g)
    c = np.mean(g * s) / np.mean(g)                 # optimal c = gamma-weighted mean
    Y = np.mean(g * (s - c) ** 2)
    rhs = np.sqrt(X * Y)
    norm = np.sqrt(np.mean(sdot ** 2) * np.mean((s - s.mean()) ** 2))
    A1 = _first_harmonic(s, t)
    return dict(R=rhs / (A1 ** 2 / 2), K2=rhs / norm, H=norm / (A1 ** 2 / 2), A1=A1)


def cycle(kind, Q, A, convention, N=4096):
    """Physical cycle: kind='lin' -> n/nbar = 1 + A sin t (harmonic in dn/n); kind='log' -> n/nbar = exp(A sin t).
    convention: strain variable used in model (B1): 'lin' (s = n/nbar - 1) or 'log' (s = ln n/nbar). gamma ∝ (n/nbar)^Q."""
    t = _grid(N)
    if kind == "lin":
        nu = 1 + A * np.sin(t); nudot = A * np.cos(t)
    elif kind == "log":
        nu = np.exp(A * np.sin(t)); nudot = A * np.cos(t) * nu
    else:
        raise ValueError(kind)
    if convention == "lin":
        s = nu - 1; sdot = nudot
    elif convention == "log":
        s = np.log(nu); sdot = nudot / nu
    else:
        raise ValueError(convention)
    return ceiling_factor(s, sdot, nu ** Q, t)


def K2_exp_float(kappa):
    from scipy.special import iv
    k = float(kappa)
    I0, I1 = iv(0, k), iv(1, k)
    return 2 * np.sqrt(I1 / k * (I0 - I1 / k - I1 ** 2 / I0))


# ---------------------------------------------------------------- Arb (rigorous) for the exponential profile, Eq. (B5)
def K2_exp_arb(kappa):
    """Ball enclosure of K_2(kappa) = 2 [ (I1/k)(I0 - I1/k - I1^2/I0) ]^{1/2} for an arb ball kappa > 0."""
    I0 = kappa.bessel_i(0); I1 = kappa.bessel_i(1)
    r = I1 / kappa
    return 2 * (r * (I0 - r - I1 * I1 / I0)).sqrt()


def _series_N(K):
    """Exact rational coefficients (in x = kappa^2, degree <= K) of
       N = I0 (K_2^2 - 1) = 4 r I0^2 - 4 r^2 I0 - 4 x r^3 - I0,   r = I1/kappa,
    and of its four positive-coefficient constituents (for the tail majorant)."""
    from fractions import Fraction as Fr
    from math import factorial as fa
    I0 = [Fr(1, 4 ** m * fa(m) ** 2) for m in range(K + 1)]
    r = [Fr(1, 2 * 4 ** m * fa(m) * fa(m + 1)) for m in range(K + 1)]

    def mul(a, b):
        c = [Fr(0)] * (K + 1)
        for i, u in enumerate(a):
            if u:
                for j, v in enumerate(b[:K + 1 - i]):
                    c[i + j] += u * v
        return c
    x = [Fr(0), Fr(1)] + [Fr(0)] * (K - 1)
    t1 = mul(r, mul(I0, I0)); t2 = mul(mul(r, r), I0); t3 = mul(x, mul(r, mul(r, r)))
    N = [4 * a - 4 * b - 4 * c - d for a, b, c, d in zip(t1, t2, t3, I0)]
    return N, (t1, t2, t3, I0)


def certify_exp(kmax="1.44", K=24, ncell=144, prec=256):
    """Computer-assisted proof (Arb) for gamma = exp(kappa sin wt), 0 < kappa <= kmax:
         1 < K_2(kappa) <= U(kmax)  for all kappa in (0, kmax].
    Method: K_2^2 - 1 = N(kappa)/I0(kappa) with N = sum_{k<=K} n_k x^k + E(x), x = kappa^2. The n_k (exact rationals) are
    checked to satisfy n_0 = n_1 = 0, n_2 = 1/64 and n_k >= 0 (k <= K), so N_K is increasing. The tail E is bounded by the
    tails of the four positive-coefficient products composing N: |E(x)| <= C x^{K+1}, C = sum_j tail_j(xmax)/xmax^{K+1}
    (tail_j(x)/x^{K+1} is increasing), tail_j(xmax) = full_j(xmax) - trunc_j(xmax) from Arb Bessel functions.
    Lower bound: N >= x^2 (n_2 - C xmax^{K-1}) > 0. Upper bound: on cells [a,b], K_2^2 - 1 <= (N_K(b) + C b^{K+1}) / I0(a)."""
    from flint import arb, ctx
    old = ctx.prec; ctx.prec = prec
    try:
        N, parts = _series_N(K)
        assert N[0] == 0 and N[1] == 0 and all(c >= 0 for c in N[2:])
        n2 = N[2]
        km = arb(kmax); xm = km * km

        def poly(c, xx):
            acc = arb(0)
            for v in reversed(c):
                acc = acc * xx + arb(v.numerator) / arb(v.denominator)
            return acc
        I0 = km.bessel_i(0); I1 = km.bessel_i(1); r = I1 / km
        full = (r * I0 * I0, r * r * I0, xm * r * r * r, I0)
        C = arb(0)
        for fj, cj in zip(full, parts):
            tail = fj - poly(cj, xm)
            C += tail.upper() / xm ** (K + 1)
        C = C.upper()
        margin = arb(n2.numerator) / arb(n2.denominator) - C * xm ** (K - 1)
        gt1 = bool(margin > 0)
        sup2 = None
        for i in range(ncell):
            a = km * arb(i) / ncell; b = km * arb(i + 1) / ncell
            xb = b * b
            upper = (poly(N, xb) + C * xb ** (K + 1)) / a.bessel_i(0) if i > 0 else (poly(N, xb) + C * xb ** (K + 1))
            u = upper.upper()
            sup2 = u if sup2 is None or u > sup2 else sup2
        U = (1 + sup2).sqrt().upper()
        Kend = K2_exp_arb(km)
        return dict(kmax=kmax, K=K, prec=prec, ncell=ncell, n2="1/64", tail_C=float(C), lower_margin=float(margin.lower()),
                    K2_gt1_all=gt1, K2_upper=float(U), K2_at_kmax_lo=float(Kend.lower()), K2_at_kmax_hi=float(Kend.upper()))
    finally:
        ctx.prec = old


def point_table(Qs=(1.6, 2.7, 3.7, 4.7, 4.8), As=(0.1, 0.2, 0.3)):
    rows = []
    for Q in Qs:
        for A in As:
            r = dict(Q=Q, A=A)
            for kind in ("lin", "log"):
                for conv in ("lin", "log"):
                    c = cycle(kind, Q, A, conv)
                    tag = f"{kind}cycle_{conv}conv"
                    r[f"R_{tag}"] = c["R"]; r[f"K2_{tag}"] = c["K2"]; r[f"H_{tag}"] = c["H"]; r[f"A1_{tag}"] = c["A1"]
            r["K2_exp_closed"] = K2_exp_float(Q * A)
            r["c2A2"] = -Q * A * A / 8
            rows.append(r)
    return rows
