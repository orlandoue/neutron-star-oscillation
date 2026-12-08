"""One-zone relaxation model (Theorem B and extensions).

Dimensionless form (omega = 1, phase theta = omega t, a = b = 1 so Delta M = a b = 1):

    s = s(theta)            prescribed periodic strain (default: sin theta, amplitude A = 1)
    p = M_U s - y           pressure (M_U irrelevant for the cycle work)
    u = y - s               departure from chemical equilibrium (delta mu = G u)
    dy/dtheta = -R(u, theta)   relaxation; R(., theta) nondecreasing, R(0, theta) = 0

Work done on the element per cycle (= dissipated energy):

    W = oint p ds = -oint u s'(theta) dtheta = oint u R dtheta   (on the periodic orbit)

Linear reference (constant rate, optimum omega tau = 1):  W_lin = (pi/2) Delta M A^2.
All physical cases map to this form by u -> u/(bA), t -> omega t, R -> gamma F/(b A omega);
W/W_lin is invariant under this scaling.

Numerics: implicit trapezoidal rule (2nd order, A-stable) for each step, the implicit
equation being solved by a bracketed Illinois (regula falsi) iteration, which is globally
convergent when R is nondecreasing in u.  The periodic orbit is found by shooting on the
Poincare map (bracketed Illinois on y0), not by waiting for transients.
Everything is vectorised over a batch of parameter sets.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


def _illinois(g, lo, hi, glo, ghi, tol=1e-14, maxit=100):
    """Vectorised safeguarded root finder for g increasing on [lo, hi], g(lo)<=0<=g(hi).

    Secant/regula-falsi steps (Illinois modification) with bisection fallback; stops when
    max |g| <= tol (g has slope >= 1 here, so this is also an error bound on x)."""
    lo = lo.copy(); hi = hi.copy(); glo = glo.copy(); ghi = ghi.copy()
    side = np.zeros(lo.shape, dtype=int)
    # initial guess: secant
    x = 0.5 * (lo + hi)
    for k in range(maxit):
        den = ghi - glo
        with np.errstate(invalid="ignore", divide="ignore"):
            xs = np.where(den > 0, (lo * ghi - hi * glo) / den, 0.5 * (lo + hi))
        x = np.where((xs > lo) & (xs < hi), xs, 0.5 * (lo + hi))
        if k % 6 == 5:                      # periodic bisection guarantees bracket shrinkage
            x = 0.5 * (lo + hi)
        gx = g(x)
        if np.all((np.abs(gx) <= tol) | ((hi - lo) <= 1e-14 * (1 + np.abs(x)))):
            return x
        up = gx > 0
        hi = np.where(up, x, hi); ghi = np.where(up, gx, ghi)
        lo = np.where(~up, x, lo); glo = np.where(~up, gx, glo)
        glo = np.where(up & (side == 1), 0.5 * glo, glo)
        ghi = np.where(~up & (side == -1), 0.5 * ghi, ghi)
        side = np.where(up, 1, -1)
    return x


def _newton_step(g, R, th1, h, x0, lo, hi, glo, ghi, tol=1e-14, maxit=60):
    """Safeguarded Newton for g(x) = x + (h/2) R(x, th1) - c (increasing), bracket [lo, hi].
    Falls back to bisection whenever the Newton iterate leaves the current bracket; for
    laws with jumps it converges to the jump point (bracket width -> 0)."""
    x = np.clip(x0, lo, hi)
    for _ in range(maxit):
        gx = g(x)
        if np.all((np.abs(gx) <= tol) | ((hi - lo) <= 1e-14 * (1 + np.abs(x)))):
            return x
        up = gx > 0
        hi = np.where(up, x, hi); lo = np.where(~up, x, lo)
        d = 1e-7 * (1.0 + np.abs(x))
        dg = 1.0 + 0.5 * h * (R(x + d, th1) - R(x, th1)) / d
        with np.errstate(invalid="ignore", divide="ignore"):
            xn = x - gx / dg
        ok = np.isfinite(xn) & (xn > lo) & (xn < hi)
        x = np.where(ok, xn, 0.5 * (lo + hi))
    return x


def one_period(R, y0, s, sdot, N, theta0=0.0, store=False, method="trap"):
    """Integrate one period with the implicit trapezoidal rule.

    R(u, theta) -> array (batch shape), s/sdot callables of theta.
    Returns y(2pi), work W = -oint u s' dtheta (trapezoid), W2 = oint u R dtheta,
    and optionally the trajectory.
    """
    h = TWO_PI / N
    tm = 0.5 if method == "trap" else 1.0     # theta-method: 1/2 trapezoid, 1 backward Euler
    th = theta0
    y = np.array(y0, dtype=float)
    u = y - s(th)
    r = R(u, th)
    W = 0.5 * h * (-u * sdot(th))
    W2 = 0.5 * h * (u * r)
    traj = [u.copy()] if store else None
    u_prev = u
    for n in range(N):
        th1 = theta0 + (n + 1) * h
        s1 = s(th1)
        c = y - (1.0 - tm) * h * r - s1     # u1 + tm h R(u1, th1) = c
        lo = np.minimum(0.0, c); hi = np.maximum(0.0, c)

        def g(x, th1=th1, c=c):
            return x + tm * h * R(x, th1) - c
        glo = g(lo); ghi = g(hi)
        # guard against laws violating the sign condition (bracket may fail)
        bad = (glo > 0) | (ghi < 0)
        if np.any(bad):
            span = 10.0 * (1.0 + np.abs(c))
            lo = np.where(bad, c - span, lo); hi = np.where(bad, c + span, hi)
            glo = g(lo); ghi = g(hi)
        # rate laws with a jump at u = 0 (maximal monotone graphs, e.g. sign u):
        # if g(0-) <= 0 <= g(0+) the root is exactly u1 = 0 (sliding on equilibrium)
        tiny = 1e-300
        gp = g(np.full_like(c, tiny)); gm = g(np.full_like(c, -tiny))
        zero = (gm <= 0) & (gp >= 0)
        lo = np.where(c > 0, np.maximum(lo, tiny), lo); hi = np.where(c < 0, np.minimum(hi, -tiny), hi)
        lo = np.where(zero, 0.0, lo); hi = np.where(zero, 0.0, hi)
        u1 = _newton_step(g, R, th1, tm * 2.0 * h, 2.0 * u - u_prev, lo, hi, glo, ghi)
        u1 = np.where(zero, 0.0, u1)
        u_prev = u
        # rate consistent with the implicit equation (equals R(u1) for continuous laws;
        # for laws with jumps it is the Filippov / maximal-monotone selection)
        r1 = (c - u1) / (tm * h)
        y = u1 + s1
        wgt = 0.5 * h if n == N - 1 else h
        W = W + wgt * (-u1 * sdot(th1))
        W2 = W2 + wgt * (u1 * r1)
        u, r = u1, r1
        if store:
            traj.append(u.copy())
    if store:
        return y, W, W2, np.array(traj)
    return y, W, W2


def periodic_orbit(R, s, sdot, N=2000, batch_shape=(), smin=-1.0, smax=1.0, tol=1e-11,
                   maxit=40, store=False, method="trap"):
    """Find the periodic orbit by shooting: root of d(y0) = P(y0) - y0 on [smin, smax].

    For R nondecreasing in u with R(0)=0 the interval [min s, max s] is forward invariant,
    P is nondecreasing and nonexpansive, so d is nonincreasing with d(smin)>=0>=d(smax).
    Returns dict with y0, W, W2, residual |P(y0)-y0| and number of shooting iterations.
    """
    pad = 1e-9
    lo = np.full(batch_shape, smin - pad); hi = np.full(batch_shape, smax + pad)
    dlo = one_period(R, lo, s, sdot, N, method=method)[0] - lo
    dhi = one_period(R, hi, s, sdot, N, method=method)[0] - hi
    # d is decreasing: use g = -d increasing
    glo, ghi = -dlo, -dhi
    x = 0.5 * (lo + hi)
    side = np.zeros(batch_shape, dtype=int)
    it = 0
    for it in range(1, maxit + 1):
        den = ghi - glo
        with np.errstate(invalid="ignore", divide="ignore"):
            x = np.where(den > 0, (lo * ghi - hi * glo) / den, 0.5 * (lo + hi))
        x = np.where((x >= lo) & (x <= hi), x, 0.5 * (lo + hi))
        yT = one_period(R, x, s, sdot, N, method=method)[0]
        gx = -(yT - x)
        if np.all(np.abs(gx) <= tol):
            break
        up = gx > 0
        hi = np.where(up, x, hi); ghi = np.where(up, gx, ghi)
        lo = np.where(~up, x, lo); glo = np.where(~up, gx, glo)
        glo = np.where(up & (side == 1), 0.5 * glo, glo)
        ghi = np.where(~up & (side == -1), 0.5 * ghi, ghi)
        side = np.where(up, 1, -1)
    out = one_period(R, x, s, sdot, N, store=store, method=method)
    res = {"y0": x, "W": out[1], "W2": out[2], "resid": np.abs(out[0] - x), "iters": it}
    if store:
        res["u"] = out[3]
    return res


def sine():
    return (lambda th: np.sin(th)), (lambda th: np.cos(th))


W_LIN = 0.5 * np.pi   # (pi/2) Delta M A^2 with Delta M = A = 1


def ratio_for_gammas(F, gammas, N=2000, modulation=None, s=None, sdot=None, norm=W_LIN,
                     smin=-1.0, smax=1.0, method="trap"):
    """W/norm for R = gamma * mod(theta) * F(u) (or a general callable F(u, theta)), batch over gamma.

    F(u) : rate law in units of bA.   modulation(theta) : state-dependent factor gamma(s(theta))/gamma0.
    If F accepts two arguments (u, theta) set modulation='general'.
    """
    if s is None:
        s, sdot = sine()
    g = np.asarray(gammas, dtype=float)
    if modulation == "general":
        R = lambda u, th: g * F(u, th)
    elif modulation is None:
        R = lambda u, th: g * F(u)
    else:
        R = lambda u, th: g * modulation(th) * F(u)
    res = periodic_orbit(R, s, sdot, N=N, batch_shape=g.shape, smin=smin, smax=smax, method=method)
    return res["W"] / norm, res


def maximise_over_gamma(F, N=1500, lg_range=(-4.0, 4.0), n0=49, refine=2, **kw):
    """Maximise W/W_lin over log gamma: coarse grid then two zoom levels. Returns (max, gamma*)."""
    lg = np.linspace(*lg_range, n0)
    r, _ = ratio_for_gammas(F, 10.0 ** lg, N=N, **kw)
    best_i = int(np.nanargmax(r)); best = float(r[best_i]); gbest = float(lg[best_i])
    dl = lg[1] - lg[0]
    for _ in range(refine):
        lg = np.linspace(gbest - dl, gbest + dl, 21)
        r, _ = ratio_for_gammas(F, 10.0 ** lg, N=N, **kw)
        i = int(np.nanargmax(r))
        if r[i] > best:
            best, gbest = float(r[i]), float(lg[i])
        dl = lg[1] - lg[0]
    return best, 10.0 ** gbest
