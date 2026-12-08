"""Shape factor K_2 of Theorem B' for the separable modified-Urca prefactor gamma = (1 + A sin t)^q.

    K_2^2 = 4 X (g2 - g1^2/g0),   g_j = <sin^j (1+A sin)^q>,   X = <cos^2 (1+A sin)^(-q)>,

(<.> = average over a period; strain s = sin t).  All four averages are binomial
(Gauss-hypergeometric) series in A with <sin^m> = binom(m, m/2)/2^m (m even), e.g.
g0 = 2F1(-q/2, (1-q)/2; 1; A^2).  Put z = A^2 and

    P(A) = g0 (1 - K_2^2) = g0 - 4 X (g0 g2 - g1^2) = z P1(z),      P1(0) = q/4,

so that K_2 < 1  <=>  P1(z) > 0.  The Taylor coefficients of P are obtained exactly (as
intervals, mpmath.iv) by Cauchy products of the four series; the remainder of the truncated
series is bounded by the Cauchy estimate |P_j| <= B(rho) rho^{-j}, valid because P is analytic in
|A| < 1 and, for |A| = rho < 1 and real q > 0, |1 + A sin t| lies in [1-rho, 1+rho] with Re > 0, so
   |g0| <= (1+rho)^q, |g1| <= (2/pi)(1+rho)^q, |g2| <= (1+rho)^q/2, |X| <= (1-rho)^(-q)/2,
   B = (1+rho)^q + 2 (1-rho)^(-q) (1+rho)^(2q) (1/2 + 4/pi^2).
Everything below is rigorous interval arithmetic (outward rounding) except the functions marked
"float"/"mp" which are plain high-precision evaluations used for reporting and cross-checks.
"""
from __future__ import annotations

from fractions import Fraction
from math import comb

import mpmath as mp
from mpmath import iv

iv.dps = 30


# ---------------------------------------------------------------- exact moments
def sin_moment(m: int) -> Fraction:
    """<sin^m t> over a period (exact rational)."""
    if m % 2:
        return Fraction(0)
    return Fraction(comb(m, m // 2), 2 ** m)


def _ivfrac(fr: Fraction):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


class MV:
    """Mean-value-form interval arithmetic in one variable q in Q = [qm - h, qm + h]:
    v = enclosure of f(qm), V = naive enclosure of f(Q), D = enclosure of f'(Q).
    Then f(Q) is contained in (v + D [-h, h]) intersected with V (mean value theorem)."""
    __slots__ = ("v", "V", "D")

    def __init__(self, v, V, D):
        self.v, self.V, self.D = v, V, D

    @staticmethod
    def const(c):
        c = iv.mpf(c) if not isinstance(c, iv.mpf) else c
        return MV(c, c, iv.mpf(0))

    @staticmethod
    def var(qlo, qhi):
        qm = (iv.mpf(qlo) + iv.mpf(qhi)) / 2
        return MV(qm, iv.mpf([qlo, qhi]), iv.mpf(1))

    def _c(self, o):
        return o if isinstance(o, MV) else MV.const(o)

    def __add__(self, o):
        o = self._c(o); return MV(self.v + o.v, self.V + o.V, self.D + o.D)
    __radd__ = __add__

    def __sub__(self, o):
        o = self._c(o); return MV(self.v - o.v, self.V - o.V, self.D - o.D)

    def __rsub__(self, o):
        return self._c(o) - self

    def __neg__(self):
        return MV(-self.v, -self.V, -self.D)

    def __mul__(self, o):
        o = self._c(o); return MV(self.v * o.v, self.V * o.V, self.D * o.V + self.V * o.D)
    __rmul__ = __mul__

    def __truediv__(self, c):       # division by a nonzero constant only
        c = iv.mpf(c); return MV(self.v / c, self.V / c, self.D / c)

    def enclose(self, h):
        H = iv.mpf([-h, h])
        e = self.v + self.D * H
        lo = max(e.a, self.V.a); hi = min(e.b, self.V.b)
        return iv.mpf([lo, hi])


def _binom_list(p, n):
    """[C(p, m)]_{m=0..n} for (interval or mp) p, by the recursion C(p,m+1) = C(p,m)(p-m)/(m+1)."""
    out = [p * 0 + 1]
    for m in range(n):
        out.append(out[-1] * (p - m) / (m + 1))
    return out


def _cauchy(a, b, n):
    return [sum((a[i] * b[k - i] for i in range(k + 1)), a[0] * 0) for k in range(n + 1)]


def series_coefficients(q, N, mode="iv"):
    """Taylor coefficients (in A, orders 0..N) of g0, g1, g2, X and P.  q: number or [lo, hi]."""
    if mode == "mv":                       # q = [lo, hi], mean-value form
        Q = MV.var(q[0], q[1])
        mom = [_ivfrac(sin_moment(m)) for m in range(N + 3)]
    elif mode == "iv":
        Q = iv.mpf(q) if not isinstance(q, (list, tuple)) else iv.mpf(list(q))
        mom = [_ivfrac(sin_moment(m)) for m in range(N + 3)]
    else:
        Q = mp.mpf(q)
        mom = [mp.mpf(sin_moment(m).numerator) / sin_moment(m).denominator for m in range(N + 3)]
    cp = _binom_list(Q, N)
    cm = _binom_list(-Q, N)
    g0 = [cp[m] * mom[m] for m in range(N + 1)]
    g1 = [cp[m] * mom[m + 1] for m in range(N + 1)]
    g2 = [cp[m] * mom[m + 2] for m in range(N + 1)]
    X = [cm[m] * (mom[m] - mom[m + 2]) for m in range(N + 1)]
    g02 = _cauchy(g0, g2, N)
    g11 = _cauchy(g1, g1, N)
    D = [g02[k] - g11[k] for k in range(N + 1)]
    XD = _cauchy(X, D, N)
    P = [g0[k] - 4 * XD[k] for k in range(N + 1)]
    return dict(g0=g0, g1=g1, g2=g2, X=X, P=P, q=Q)


def cauchy_B(qhi, rho):
    """Upper bound (interval upper end) of |P| on |A| = rho, for all q <= qhi (q > 0)."""
    r = iv.mpf(rho); Q = iv.mpf(qhi)
    up = (1 + r) ** Q
    dn = (1 - r) ** (-Q)
    B = up + 2 * dn * up * up * (iv.mpf(1) / 2 + 4 / iv.pi ** 2)
    return iv.mpf(B.b)


def cauchy_g0(qhi, rho):
    r = iv.mpf(rho); Q = iv.mpf(qhi)
    return iv.mpf(((1 + r) ** Q).b)


class P1Enclosure:
    """Rigorous enclosure of P1(z) = P(A)/A^2 and of g0(z) for q in a given interval,
    valid for 0 <= A <= Amax < rho.  Truncation order N = 2K in A."""

    def __init__(self, qint, K=30, rho=0.6, Amax=0.3):
        lo, hi = (qint, qint) if not isinstance(qint, (list, tuple)) else qint
        assert 0 < lo <= hi and 0 < Amax < rho < 1
        self.K, self.rho, self.Amax, self.qint = K, rho, Amax, (lo, hi)
        N = 2 * K
        if lo != hi:
            c = series_coefficients([lo, hi], N, "mv")
            h = (iv.mpf(hi) - iv.mpf(lo)) / 2
            h = h.b
            c = {k: [x.enclose(h) for x in v] for k, v in c.items() if k != "q"}
        else:
            c = series_coefficients(lo, N, "iv")
        # P is even: P_{2k+2} -> coefficient of z^k in P1 (odd coefficients are 0 exactly and
        # contribute only rounding noise; they are bounded by the tail estimate below instead).
        self.p = [c["P"][2 * k + 2] for k in range(K - 1 + 1) if 2 * k + 2 <= N]
        self.g = [c["g0"][2 * k] for k in range(K + 1)]
        self.P0 = c["P"][0]
        rA = iv.mpf(Amax) / rho
        B = cauchy_B(hi, rho)
        Bg = cauchy_g0(hi, rho)
        # |sum_{j > N} P_j A^j| / A^2 <= B rho^-2 (A/rho)^(N-1) / (1 - A/rho)   for A <= Amax
        self.tailP1 = iv.mpf((B / iv.mpf(rho) ** 2 * rA ** (N - 1) / (1 - rA)).b)
        self.tailg0 = iv.mpf((Bg * rA ** (N + 1) / (1 - rA)).b)
        # odd coefficients (should be 0): include them rigorously as an extra error term
        odd = iv.mpf(0)
        for j in range(1, N + 1, 2):
            odd += abs(c["P"][j]) * iv.mpf(Amax) ** max(j - 2, 0)
        self.oddP1 = iv.mpf(odd.b)

    def P1(self, z0, z1):
        Z = iv.mpf([z0, z1])
        s = iv.mpf(0)
        for k, pk in enumerate(self.p):
            s += pk * Z ** k
        e = self.tailP1 + self.oddP1
        return s + iv.mpf([-e.b, e.b])

    def dP1(self, z0, z1):
        Z = iv.mpf([z0, z1])
        s = iv.mpf(0)
        for k, pk in enumerate(self.p):
            if k:
                s += k * pk * Z ** (k - 1)
        # tail: sum_{k>=K} k |p_k| z^(k-1), |p_k| <= B rho^-(2k+2)  (Cauchy), r = z/rho^2 < 1
        r = iv.mpf(z1) / iv.mpf(self.rho) ** 2
        K = len(self.p)
        B = cauchy_B(self.qint[1], self.rho)
        t = B / iv.mpf(self.rho) ** 4 * r ** (K - 1) * (K / (1 - r) + 1 / (1 - r) ** 2)
        return s + iv.mpf([-t.b, t.b])

    def g0(self, z0, z1):
        Z = iv.mpf([z0, z1])
        s = iv.mpf(0)
        for k, gk in enumerate(self.g):
            s += gk * Z ** k
        return s + iv.mpf([-self.tailg0.b, self.tailg0.b])


def certify_box(qlo, qhi, Amax=0.3, nq0=32, nz=60, K=30, rho=0.6, max_depth=8):
    """Prove P1 > 0 (i.e. K_2 < 1) on [qlo, qhi] x (0, Amax] and give a rigorous lower bound of K_2.

    The q-range is split in nq0 cells (bisected on failure); z = A^2 in [0, Amax^2] in nz cells.
    Returns dict(ok, min_P1_lower, K2_lower, cells, failures)."""
    stack = [(qlo + (qhi - qlo) * i / nq0, qlo + (qhi - qlo) * (i + 1) / nq0, 0) for i in range(nq0)]
    zmax = Amax ** 2
    minP = None; K2lo = None; ncell = 0; fails = []
    while stack:
        a, b, d = stack.pop()
        enc = P1Enclosure([a, b], K=K, rho=rho, Amax=Amax)
        okcell = True; cellmin = None; cellK2 = None
        for j in range(nz):
            z0 = zmax * j / nz; z1 = zmax * (j + 1) / nz
            P1 = enc.P1(z0, z1)
            if not P1.a > 0:
                okcell = False; break
            g0 = enc.g0(z0, z1)
            # K2^2 = 1 - z P1 / g0 >= 1 - z1 * P1.b / g0.a
            k2sq_lo = 1 - iv.mpf(z1) * iv.mpf(P1.b) / iv.mpf(g0.a)
            cellmin = P1.a if cellmin is None else min(cellmin, P1.a)
            kl = iv.sqrt(iv.mpf(k2sq_lo.a)).a
            cellK2 = kl if cellK2 is None else min(cellK2, kl)
        if okcell:
            ncell += 1
            minP = cellmin if minP is None else min(minP, cellmin)
            K2lo = cellK2 if K2lo is None else min(K2lo, cellK2)
        elif d < max_depth:
            m = 0.5 * (a + b)
            stack += [(a, m, d + 1), (m, b, d + 1)]
        else:
            fails.append((a, b))
    return dict(ok=not fails, min_P1_lower=float(minP) if minP is not None else None,
                K2_lower=float(K2lo) if K2lo is not None else None, cells=ncell, failures=fails)


# ---------------------------------------------------------------- reporting helpers (mp)
def K2_mp(q, A, dps=30):
    """High-precision K_2 by adaptive quadrature (independent of the series)."""
    with mp.workdps(dps):
        q = mp.mpf(q); A = mp.mpf(A)
        f = lambda g: mp.quad(g, [0, mp.pi / 2, mp.pi, 3 * mp.pi / 2, 2 * mp.pi]) / (2 * mp.pi)
        G = lambda t: (1 + A * mp.sin(t)) ** q
        g0 = f(G); g1 = f(lambda t: G(t) * mp.sin(t)); g2 = f(lambda t: G(t) * mp.sin(t) ** 2)
        X = f(lambda t: mp.cos(t) ** 2 / G(t))
        return mp.sqrt(4 * X * (g2 - g1 ** 2 / g0))


def K2_hyp(q, A, dps=30):
    """K_2 from the Gauss-hypergeometric closed forms:
       <(1+A sin)^p> = 2F1(-p/2, (1-p)/2; 1; A^2),
       <sin (1+A sin)^p> = (1/(p+1)) d/dA <(1+A sin)^(p+1)>, <sin^2 (1+A sin)^p> via d^2/dA^2,
       <cos^2 (1+A sin)^p> = <(1+A sin)^p> - <sin^2 (1+A sin)^p>  (derivatives by mpmath.diff)."""
    with mp.workdps(dps):
        q = mp.mpf(q); A = mp.mpf(A)
        H = lambda p, a: mp.hyp2f1(-p / 2, (1 - p) / 2, 1, a * a)
        g0 = H(q, A)
        g1 = mp.diff(lambda a: H(q + 1, a), A) / (q + 1)
        g2 = mp.diff(lambda a: H(q + 2, a), A, 2) / ((q + 1) * (q + 2))
        s2m = mp.diff(lambda a: H(2 - q, a), A, 2) / ((1 - q) * (2 - q)) if q not in (1, 2) else None
        if s2m is None:      # removable singularity of this route: fall back to quadrature
            return K2_mp(q, A, dps)
        X = H(-q, A) - s2m
        return mp.sqrt(4 * X * (g2 - g1 ** 2 / g0))


def c2(q):
    return -q / 8.0


def c4(q):
    return q * (q ** 3 + 4 * q ** 2 + 2 * q - 8) / 128.0


def K2_series(q, A):
    return 1 + c2(q) * A ** 2 + c4(q) * A ** 4


def Astar_mp(q, bracket=(0.05, 0.98)):
    """Numerical first crossing K_2 = 1 (mp findroot on the series route)."""
    f = lambda A: K2_mp(q, A) - 1
    # coarse scan for the first sign change
    import numpy as np
    As = np.linspace(bracket[0], bracket[1], 94)
    prev = f(As[0])
    for a0, a1 in zip(As[:-1], As[1:]):
        cur = f(a1)
        if prev < 0 <= cur:
            return mp.findroot(f, (a0, a1), solver="anderson")
        prev = cur
    return None


def certify_Astar(q, Aguess, delta=1e-8, delta1=2e-3, K=None, nz=400):
    """Rigorous enclosure of the first crossing A*(q) for a point value q:
       (i) P1 > 0 on z in [0, (A*-delta1)^2]; (ii) dP1/dz < 0 on [(A*-delta1)^2, (A*+delta)^2];
       (iii) P1((A*-delta)^2) > 0 > P1((A*+delta)^2).
    Then K_2 < 1 on (0, A*-delta], K_2 = 1 exactly once in [A*-delta, A*+delta], K_2 > 1 just above."""
    Ahi = float(Aguess) + delta
    rho = min(0.985, Ahi + 0.5 * (1 - Ahi))
    if K is None:
        # choose K so that the tail (A/rho)^(2K) is < 1e-25 relative
        import math
        K = int(math.ceil(25 * math.log(10) / (-2 * math.log(Ahi / rho)))) + 5
    enc = P1Enclosure(q, K=K, rho=rho, Amax=Ahi)
    za = (float(Aguess) - delta1) ** 2
    ok1 = True; minP = None
    for j in range(nz):
        z0 = za * j / nz; z1 = za * (j + 1) / nz
        v = enc.P1(z0, z1)
        ok1 &= bool(v.a > 0)
        minP = v.a if minP is None else min(minP, v.a)
    d = enc.dP1(za, Ahi ** 2)
    ok2 = bool(d.b < 0) and bool(enc.tailP1.b + enc.oddP1.b < 1e-12)
    lo = enc.P1((float(Aguess) - delta) ** 2, (float(Aguess) - delta) ** 2)
    hi = enc.P1(Ahi ** 2, Ahi ** 2)
    ok3 = bool(lo.a > 0) and bool(hi.b < 0)
    return dict(q=q, A_lo=float(Aguess) - delta, A_hi=Ahi, ok=ok1 and ok2 and ok3, K=K, rho=rho,
                min_P1_lower=float(minP), dP1_upper=float(d.b), tail=float(enc.tailP1.b))
