"""Arb (FLINT) ball-arithmetic re-certification of K_2 < 1 for gamma = (1 + A sin t)^Q (Corollary cor:size).

Independent re-implementation of k2_power.py (which uses mpmath.iv) with python-flint's `arb` and
`arb_poly`: every operation returns a midpoint-radius ball that is guaranteed to contain the exact result
(Johansson, IEEE Trans. Comput. 66, 1281 (2017)). Nothing here uses floating-point arithmetic for any quantity
that enters a proof; floats appear only as *inputs* (box endpoints, which are converted exactly, since every
binary float is an exact dyadic rational) and in reporting.

Mathematics (identical to k2_power.py / thmB.tex):
    K_2^2 = 4 X (g2 - g1^2/g0),   g_j = <sin^j (1+A sin)^Q>,   X = <cos^2 (1+A sin)^(-Q)>,
    P(A) = g0 (1 - K_2^2) = g0 - 4 X (g0 g2 - g1^2) = z P1(z),  z = A^2,   P1(0) = Q/4,
    K_2 < 1  <=>  P1(z) > 0   (g0 > 0).
Taylor coefficients in A up to order N = 2K: Cauchy products of the four binomial series (exact rational
moments <sin^m> = C(m, m/2)/2^m, <sin^m cos^2> = <sin^m> - <sin^(m+2)>), in ball arithmetic.  For a Q-cell
[Q_lo, Q_hi] the coefficients are enclosed in mean-value form, c(Q) in c(Q_m) + c'([Q]) [-h, h], intersected
with the naive ball enclosure c([Q]); c' is propagated exactly by the product rule (first-order jets).
Analytic tail (Cauchy estimate, P analytic in |A| < 1): for real Q > 0 and complex |A| = rho < 1,
    |1 + A sin t| in [1-rho, 1+rho], Re > 0,  hence  |P| <= B(rho) = (1+rho)^Q + 2 (1-rho)^(-Q) (1+rho)^(2Q) (1/2 + 4/pi^2),
so |P_j| <= B rho^(-j) and, for 0 <= A <= A_max < rho,
    |sum_{j>N} P_j A^j| / A^2 <= B rho^(-2) (A_max/rho)^(N-1) / (1 - A_max/rho)      (P1 tail)
    |sum_{j>N} g0_j A^j|      <= (1+rho)^Q (A_max/rho)^(N+1) / (1 - A_max/rho)          (g0 tail)
    |sum_{k>=K} k p_k z^(k-1)| <= B rho^(-4) r^(K-1) (K/(1-r) + 1/(1-r)^2),  r = z/rho^2  (dP1/dz tail)
with B evaluated at Q_hi (B is increasing in Q).  All bounds are evaluated in Arb.
"""
from __future__ import annotations

from math import comb

import flint
from flint import arb, arb_poly, ctx

FLINT_VERSION = getattr(flint, "__FLINT_VERSION__", "unknown")
PYTHON_FLINT_VERSION = flint.__version__


def set_prec(bits: int):
    ctx.prec = int(bits)


def ball(lo, hi=None):
    """Ball containing the closed interval [lo, hi] (lo, hi floats/ints/strings; floats are exact dyadics)."""
    a = arb(lo)
    return a if hi is None else arb.union(a, arb(hi))


def _moment(m: int) -> arb:
    if m % 2:
        return arb(0)
    return arb(comb(m, m // 2)) / arb(2) ** m


class Jet:
    """First-order jet in Q for a truncated power series in A: (value at Q_m, naive enclosure on [Q], d/dQ on [Q])."""
    __slots__ = ("v", "V", "D")

    def __init__(self, v, V, D):
        self.v, self.V, self.D = v, V, D

    def mul(self, o, n):
        t = lambda p: p.truncate(n + 1) if p.length() > n + 1 else p
        return Jet(t(self.v * o.v), t(self.V * o.V), t(self.D * o.V + self.V * o.D))

    def sub(self, o):
        return Jet(self.v - o.v, self.V - o.V, self.D - o.D)

    def scale(self, c):
        return Jet(self.v * c, self.V * c, self.D * c)


def _binom_jet(Qm: arb, QB: arb, n: int, sign: int):
    """Coefficient lists of C(sign*Q, m), m = 0..n, at Q_m, on [Q], and d/dQ on [Q]."""
    pm, pB = sign * Qm, sign * QB
    v = [arb(1)]; V = [arb(1)]; D = [arb(0)]
    for m in range(n):
        v.append(v[-1] * (pm - m) / (m + 1))
        V.append(V[-1] * (pB - m) / (m + 1))
        # d/dQ [c_m (sQ - m)/(m+1)] = (c_m' (sQ - m) + s c_m)/(m+1)
        D.append((D[-1] * (pB - m) + sign * V[-2]) / (m + 1))
    return v, V, D


def qcell(qlo, qhi=None) -> arb:
    """Ball containing [qlo, qhi]; endpoints may be arb balls, decimal strings or floats (exact dyadics)."""
    a = qlo if isinstance(qlo, arb) else arb(qlo)
    if qhi is None:
        return a
    b = qhi if isinstance(qhi, arb) else arb(qhi)
    return arb.union(a, b)


def series_jets(QB: arb, N: int):
    """Jets of g0, g1, g2, X, P (power series in A, orders 0..N) for Q in the ball QB."""
    Qm = QB.mid()
    mom = [_moment(m) for m in range(N + 3)]
    cp = _binom_jet(Qm, QB, N, +1)
    cm = _binom_jet(Qm, QB, N, -1)

    def jet(c, w):
        return Jet(*(arb_poly([c[i][m] * w[m] for m in range(N + 1)]) for i in range(3)))
    g0 = jet(cp, mom)
    g1 = jet(cp, mom[1:])
    g2 = jet(cp, mom[2:])
    X = jet(cm, [mom[m] - mom[m + 2] for m in range(N + 1)])
    Dd = g0.mul(g2, N).sub(g1.mul(g1, N))
    P = g0.sub(X.mul(Dd, N).scale(arb(4)))
    return dict(g0=g0, g1=g1, g2=g2, X=X, P=P)


def _coef(p: arb_poly, j: int) -> arb:
    c = p.coeffs()
    return c[j] if j < len(c) else arb(0)


def _mv(j: Jet, k: int, h: arb) -> arb:
    """Mean-value enclosure of coefficient k on the Q-cell, intersected with the naive one."""
    e = _coef(j.v, k) + _coef(j.D, k) * h
    try:
        return arb.intersection(e, _coef(j.V, k))
    except Exception:          # empty intersection cannot happen for correct enclosures
        raise AssertionError("inconsistent enclosures")


def cauchy_B(qhi, rho) -> arb:
    r = arb(rho); Q = qhi if isinstance(qhi, arb) else arb(qhi)
    up = (1 + r) ** Q
    dn = (1 - r) ** (-Q)
    return up + 2 * dn * up * up * (arb(1) / 2 + 4 / arb.pi() ** 2)


class P1Arb:
    """Rigorous Arb enclosure of P1(z) = P(A)/A^2, dP1/dz and g0(z) for Q in [qlo, qhi], 0 <= A <= Amax < rho."""

    def __init__(self, qlo, qhi=None, K=30, rho=0.6, Amax=0.3):
        QB = qcell(qlo, qhi)
        Amax = arb(Amax) if not isinstance(Amax, arb) else Amax
        assert QB > 0 and Amax > 0 and Amax < arb(rho) and rho < 1
        self.K, self.rho, self.Amax, self.QB = K, rho, Amax, QB
        N = 2 * K
        J = series_jets(QB, N)
        H = arb(0, QB.rad())                               # [-h, h], h = radius of the Q-cell
        qhi = QB.upper()
        Pc = [_mv(J["P"], j, H) for j in range(N + 1)]
        gc = [_mv(J["g0"], j, H) for j in range(N + 1)]
        self.P0 = Pc[0]
        self.p = arb_poly([Pc[2 * k + 2] for k in range(K)])              # P1 coefficients in z
        self.dp = self.p.derivative()
        self.g = arb_poly([gc[2 * k] for k in range(K + 1)])               # g0 in z
        rA = Amax / arb(rho)
        B = cauchy_B(qhi, rho)
        self.B = B
        self.tailP1 = (B / arb(rho) ** 2 * rA ** (N - 1) / (1 - rA)).upper()
        self.tailg0 = ((1 + arb(rho)) ** qhi * rA ** (N + 1) / (1 - rA)).upper()
        odd = arb(0)
        for j in range(1, N + 1, 2):                       # odd coefficients vanish identically; bound them anyway
            odd += abs(Pc[j]) * Amax ** max(j - 2, 0)
        self.oddP1 = odd.upper()
        g0_odd = arb(0)
        for j in range(1, N + 1, 2):
            g0_odd += abs(gc[j]) * Amax ** j
        self.oddg0 = g0_odd.upper()

    @staticmethod
    def _pm(e: arb) -> arb:
        return arb(0, 1) * e                               # [-e, e]

    def P1(self, z0, z1=None) -> arb:
        Z = ball(z0, z1)
        return self.p(Z) + self._pm(self.tailP1 + self.oddP1)

    def g0(self, z0, z1=None) -> arb:
        Z = ball(z0, z1)
        return self.g(Z) + self._pm(self.tailg0 + self.oddg0)

    def dP1(self, z0, z1) -> arb:
        Z = ball(z0, z1)
        r = arb(z1) / arb(self.rho) ** 2
        K = self.K
        t = self.B / arb(self.rho) ** 4 * r ** (K - 1) * (K / (1 - r) + 1 / (1 - r) ** 2)
        return self.dp(Z) + self._pm(t.upper())


def _f_up(x: arb) -> float:
    """A float >= every point of the ball (outward rounding by one ulp after conversion)."""
    import math
    return math.nextafter(float(x.upper().mid()) + float(x.upper().rad()), math.inf)


def _f_lo(x: arb) -> float:
    import math
    return math.nextafter(float(x.lower().mid()) - float(x.lower().rad()), -math.inf)


def _split(QB: arb):
    lo, hi, m = QB.lower(), QB.upper(), QB.mid()
    return arb.union(lo, m), arb.union(m, hi)


def certify_box_arb(qlo="1.6", qhi="4.8", Amax="0.3", nq0=320, nz=60, K=30, rho=0.6, max_depth=8,
                    Amin_report="0.05"):
    """Branch and bound over [qlo, qhi] x [0, Amax^2] (z = A^2): prove P1 > 0 and g0 > 0 on every box.

    Endpoints are decimal strings converted to Arb balls (so 1.6, 4.8, 0.3 are enclosed exactly). Q-cells start
    as nq0 equal cells (each a ball containing [Q_i, Q_{i+1}]; neighbouring cells share their endpoint balls, so
    the union covers [qlo, qhi]) and are bisected on failure; z is split into nz cells.
    Reports: number of boxes, min lower bound of P1, rigorous K2 lower bound, kappa = min P1_lo/g0_hi (so that
    K2^2 <= 1 - kappa A^2 on the whole domain) and the max of the rigorous K2 upper bound
    (K2^2 <= 1 - z0 P1_lo/g0_hi) on the intersection with z >= Amin_report^2."""
    a0, b0 = arb(qlo), arb(qhi)
    Am = arb(Amax); zmax = Am ** 2; zrep = arb(Amin_report) ** 2
    ends = [a0 + (b0 - a0) * i / nq0 for i in range(nq0)] + [b0]
    stack = [(arb.union(ends[i], ends[i + 1]), 0) for i in range(nq0)]
    boxes = 0; qcells = 0; fails = []
    minP = None; K2lo = None; kappa = None; K2up_rep = None; maxP1rad = 0.0; tail = None
    zs = [zmax * j / nz for j in range(nz + 1)]
    while stack:
        QB, d = stack.pop()
        enc = P1Arb(QB, None, K=K, rho=rho, Amax=Am)
        tail = enc.tailP1 if tail is None else arb.max(tail, enc.tailP1)
        ok = True; loc = []
        for j in range(nz):
            z0, z1 = zs[j], zs[j + 1]
            Z = arb.union(z0, z1)
            P1 = enc.p(Z) + enc._pm(enc.tailP1 + enc.oddP1)
            g0 = enc.g(Z) + enc._pm(enc.tailg0 + enc.oddg0)
            if not (P1 > 0 and g0 > 0):
                ok = False; break
            loc.append((z0, z1, P1, g0))
        if not ok:
            if d < max_depth:
                stack += [(c, d + 1) for c in _split(QB)]
            else:
                fails.append(str(QB))
            continue
        qcells += 1
        for z0, z1, P1, g0 in loc:
            boxes += 1
            maxP1rad = max(maxP1rad, float(P1.rad()))
            Plo = P1.lower(); Phi = P1.upper(); glo = g0.lower(); ghi = g0.upper()
            minP = Plo if minP is None else arb.min(minP, Plo)
            k = Plo / ghi
            kappa = k if kappa is None else arb.min(kappa, k)
            k2sq_lo = (1 - z1.upper() * Phi / glo).lower()          # K2^2 >= this
            kl = k2sq_lo.sqrt().lower() if k2sq_lo > 0 else arb(0)
            K2lo = kl if K2lo is None else arb.min(K2lo, kl)
            if not z1 < zrep:
                z0 = arb.max(z0, zrep)
                ku = (1 - z0.lower() * Plo / ghi).upper().sqrt().upper()
                K2up_rep = ku if K2up_rep is None else arb.max(K2up_rep, ku)
    return dict(ok=not fails, q_cells=qcells, boxes=boxes, failures=fails,
                min_P1_lower=_f_lo(minP) if minP is not None else None,
                K2_lower=_f_lo(K2lo) if K2lo is not None else None,
                kappa_lower=_f_lo(kappa) if kappa is not None else None,
                K2_upper_max_A_ge_Amin=_f_up(K2up_rep) if K2up_rep is not None else None,
                Amin_report=str(Amin_report), max_P1_radius=maxP1rad, tail_P1_max=_f_up(tail))


def certify_Astar_arb(q, Aguess, delta=1e-8, delta1=2e-3, K=None, nz=400):
    """Arb version of k2_power.certify_Astar for a point Q (q: decimal string or float).
    (i) P1 > 0 on z in [0, (A*-delta1)^2]; (ii) dP1/dz < 0 on [(A*-delta1)^2, (A*+delta)^2];
    (iii) P1((A*-delta)^2) > 0 > P1((A*+delta)^2)."""
    import math
    Ahi = float(Aguess) + delta
    rho = min(0.985, Ahi + 0.5 * (1 - Ahi))
    if K is None:
        K = int(math.ceil(25 * math.log(10) / (-2 * math.log(Ahi / rho)))) + 5
    enc = P1Arb(str(q), None, K=K, rho=rho, Amax=Ahi)
    za = arb(float(Aguess) - delta1) ** 2
    ok1 = True; minP = None
    for j in range(nz):
        v = enc.P1(za * j / nz, za * (j + 1) / nz)
        ok1 &= bool(v > 0)
        minP = v.lower() if minP is None else arb.min(minP, v.lower())
    d = enc.dP1(za, arb(Ahi) ** 2)
    ok2 = bool(d < 0) and bool(enc.tailP1 + enc.oddP1 < arb("1e-12"))
    lo = enc.P1(arb(float(Aguess) - delta) ** 2)
    hi = enc.P1(arb(Ahi) ** 2)
    ok3 = bool(lo > 0) and bool(hi < 0)
    return dict(q=str(q), A_lo=float(Aguess) - delta, A_hi=Ahi, ok=ok1 and ok2 and ok3, ok_parts=[ok1, ok2, ok3],
                K=K, rho=rho, min_P1_lower=_f_lo(minP), dP1_upper=_f_up(d), tail=_f_up(enc.tailP1))


def certify_stair_cell_arb(qlo, qhi, Aupper, nz=200, max_depth=6, tail_digits=12):
    """K2 < 1 on [qlo, qhi] x (0, Aupper] (qlo, qhi decimal strings; Aupper float): bisection in Q, nz z-cells."""
    import math
    rho = min(0.985, Aupper + 0.5 * (1 - Aupper))
    K = int(math.ceil(tail_digits * math.log(10) / (-2 * math.log(Aupper / rho)))) + 5
    zmax = arb(Aupper) ** 2
    stack = [(qcell(qlo, qhi), 0)]; ok = True; nsub = 0; minP = None
    while stack:
        QB, d = stack.pop()
        enc = P1Arb(QB, None, K=K, rho=rho, Amax=Aupper)
        good = True; cm = None
        for j in range(nz):
            v = enc.P1(zmax * j / nz, zmax * (j + 1) / nz)
            if not v > 0:
                good = False; break
            cm = v.lower() if cm is None else arb.min(cm, v.lower())
        if good:
            nsub += 1
            minP = cm if minP is None else arb.min(minP, cm)
        elif d < max_depth:
            stack += [(c, d + 1) for c in _split(QB)]
        else:
            ok = False
    return dict(q_lo=str(qlo), q_hi=str(qhi), A_upper=Aupper, K=K, rho=rho, subcells=nsub, ok=ok,
                boxes=nsub * nz, min_P1_lower=_f_lo(minP) if minP is not None else None)


def K2_point_arb(q, A, K=60, rho=None):
    """Rigorous enclosure of K_2(q, A) at a point (cross-checks), from the series + analytic tail."""
    Af = float(A)
    rho = rho if rho is not None else min(0.985, Af + 0.5 * (1 - Af))
    enc = P1Arb(str(q), None, K=K, rho=rho, Amax=A)
    z = arb(A) ** 2
    k2sq = 1 - z * enc.P1(z) / enc.g0(z)
    return k2sq.sqrt()
