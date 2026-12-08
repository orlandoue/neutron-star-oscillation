"""Two coupled reaction channels (Phase 2.3).

State u in R^2 (departures from equilibrium), delta mu = G u, du/dtheta = -Lam(delta mu, theta) - b cos(theta)
(s = sin theta, a = G b).  Work per cycle  W = -oint a.u s' dtheta,  reference  (pi/2) b^T G b.

Implicit trapezoid with Newton (finite-difference 2x2 Jacobian, vectorised over a batch),
periodic orbit by Newton shooting on u(0) (finite-difference monodromy matrix).
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2 * np.pi


def _solve2(J, r):
    """Solve batched 2x2 systems J x = r. J: (...,2,2), r: (...,2)."""
    a, b_, c, d = J[..., 0, 0], J[..., 0, 1], J[..., 1, 0], J[..., 1, 1]
    det = a * d - b_ * c
    return np.stack([(d * r[..., 0] - b_ * r[..., 1]) / det, (-c * r[..., 0] + a * r[..., 1]) / det], axis=-1)


def one_period(Lam, u0, G, b, N):
    """Lam(mu, theta) -> rate array (...,2).  G: (...,2,2), b: (...,2).  Returns u(2pi), W."""
    h = TWO_PI / N
    u = np.array(u0, float)
    a = np.einsum("...ij,...j->...i", G, b)
    mu = np.einsum("...ij,...j->...i", G, u)
    f = -Lam(mu, 0.0) - b * np.cos(0.0)
    W = 0.5 * h * (-(a * u).sum(-1) * np.cos(0.0))
    eye = np.eye(2)
    for n in range(N):
        th1 = (n + 1) * h
        rhs = u + 0.5 * h * f - 0.5 * h * b * np.cos(th1)

        def resid(x):
            m = np.einsum("...ij,...j->...i", G, x)
            return x + 0.5 * h * Lam(m, th1) - rhs
        x = u + h * f                        # explicit predictor
        for _ in range(30):
            r = resid(x)
            if np.max(np.abs(r)) < 1e-13:
                break
            J = np.empty(x.shape + (2,))
            for k in range(2):
                dx = 1e-7 * (1 + np.abs(x[..., k]))
                xp = x.copy(); xp[..., k] += dx
                J[..., :, k] = (resid(xp) - r) / dx[..., None]
            x = x - _solve2(J, r)
        u = x
        mu = np.einsum("...ij,...j->...i", G, u)
        f = -Lam(mu, th1) - b * np.cos(th1)
        wgt = 0.5 * h if n == N - 1 else h
        W = W + wgt * (-(a * u).sum(-1) * np.cos(th1))
    return u, W


def periodic(Lam, G, b, N=600, iters=8, tol=1e-11):
    shape = b.shape[:-1]
    u0 = np.zeros(shape + (2,))
    for _ in range(iters):
        uT, _ = one_period(Lam, u0, G, b, N)
        d = uT - u0
        if np.max(np.abs(d)) < tol:
            break
        J = np.empty(shape + (2, 2))
        for k in range(2):
            e = np.zeros(2); e[k] = 1e-6
            uTk, _ = one_period(Lam, u0 + e, G, b, N)
            J[..., :, k] = (uTk - (u0 + e)) - d
        J /= 1e-6
        u0 = u0 - _solve2(J, d)
    uT, W = one_period(Lam, u0, G, b, N)
    return u0, W, np.max(np.abs(uT - u0), axis=-1)
