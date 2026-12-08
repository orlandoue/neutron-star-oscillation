"""Periodic orbit of the one-zone model as a global (cyclic) implicit system, solved by damped Newton.

Unknowns u_n = u(theta_n), n = 0..N-1, theta_n = 2 pi n / N, periodic.  Discretisation
(theta-method, tm = 1/2 trapezoid, tm = 1 backward Euler), indices mod N:

    u_{n+1} - u_n + h [ (1-tm) R(u_n, th_n) + tm R(u_{n+1}, th_{n+1}) ] + (s_{n+1} - s_n) = 0 .

This is the same discrete scheme as onezone.one_period (periodic fixed point), but all time
steps are solved simultaneously: the Jacobian is cyclic bidiagonal (sparse), so each Newton
iteration costs O(N) vectorised work.  Batched over many parameter sets (block-diagonal).
For R nondecreasing in u the residual map is monotone; Newton is globalised by backtracking.
Work: W = -oint u s' dtheta (trapezoid) and W2 = oint u R dtheta (consistency check).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

TWO_PI = 2.0 * np.pi


def periodic_orbit_colloc(R, s, sdot, N=800, batch_shape=(), method="trap", u0=None,
                          tol=1e-12, maxit=80, reg=1e-14):
    tm = 0.5 if method == "trap" else 1.0
    h = TWO_PI / N
    th = np.arange(N) * h
    B = int(np.prod(batch_shape)) if batch_shape else 1
    sv = s(th); sd = sdot(th)
    ds = np.roll(sv, -1) - sv                                  # s_{n+1} - s_n
    TH = np.broadcast_to(th, (B, N))
    if u0 is None:
        u = -np.broadcast_to(sd, (B, N)).copy() * 0.5          # crude guess (linear, gamma=1)
    else:
        u = np.asarray(u0, float).reshape(B, N).copy()

    def Rb(uu):
        return np.asarray(R(uu.reshape(batch_shape + (N,)) if batch_shape else uu.reshape(N),
                            TH.reshape(batch_shape + (N,)) if batch_shape else th), float).reshape(B, N)

    def resid(uu, rr):
        u1 = np.roll(uu, -1, axis=1); r1 = np.roll(rr, -1, axis=1)
        return u1 - uu + h * ((1 - tm) * rr + tm * r1) + ds[None, :]

    r = Rb(u); F = resid(u, r)
    nrm = np.sqrt(np.mean(F ** 2, axis=1))
    rows_n = np.arange(B * N)
    blk = (rows_n // N) * N
    col_next = blk + (rows_n % N + 1) % N
    it = 0
    for it in range(1, maxit + 1):
        if np.all(nrm < tol):
            break
        d = 1e-7 * (1 + np.abs(u))
        Rp = (Rb(u + d) - r) / d                               # dR/du (finite difference)
        diag = (-1 + h * (1 - tm) * Rp - reg).ravel()
        offd = (1 + h * tm * np.roll(Rp, -1, axis=1)).ravel()
        J = sp.csr_matrix((np.concatenate([diag, offd]),
                           (np.concatenate([rows_n, rows_n]), np.concatenate([rows_n, col_next]))),
                          shape=(B * N, B * N))
        try:
            du = spla.spsolve(J.tocsc(), -F.ravel()).reshape(B, N)
        except Exception:
            break
        if not np.all(np.isfinite(du)):
            du = np.nan_to_num(du)
        lam = np.ones((B, 1))
        for _ in range(30):                                    # backtracking per batch element
            un = u + lam * du
            rn = Rb(un)
            Fn = resid(un, rn)
            nn = np.sqrt(np.mean(Fn ** 2, axis=1))
            bad = ~(nn <= (1 - 1e-4 * lam[:, 0]) * nrm) & (nrm >= tol)
            if not np.any(bad):
                break
            lam[bad] *= 0.5
        u, r, F, nrm = un, rn, Fn, nn
    # work integrals (periodic trapezoid = rectangle rule on the uniform grid)
    W = -h * np.sum(u * sd[None, :], axis=1)
    W2 = h * np.sum(u * r, axis=1)
    shp = batch_shape if batch_shape else ()
    return {"W": W.reshape(shp), "W2": W2.reshape(shp), "resid": nrm.reshape(shp), "iters": it,
            "u": u.reshape(shp + (N,))}


def periodic_orbit_colloc_vec(Lam, G, b, N=600, method="trap", tol=1e-12, maxit=60, reg=1e-14):
    """Vector version (coupled channels).  State u in R^n, batch B:
        du/dtheta = -Lam(mu, theta) - b s'(theta),  mu = G u,  s = sin theta.
    G: (B, n, n), b: (B, n).  Lam(mu (B,N,n), theta (N,)) -> (B,N,n).
    Returns W = -oint (G b).u s' dtheta, W2 = oint mu.Lam dtheta (entropy production), resid."""
    tm = 0.5 if method == "trap" else 1.0
    G = np.asarray(G, float); b = np.asarray(b, float)
    B, n = b.shape
    h = TWO_PI / N
    th = np.arange(N) * h
    ds = np.roll(np.sin(th), -1) - np.sin(th)
    sd = np.cos(th)
    a = np.einsum("bij,bj->bi", G, b)
    U = -0.5 * b[:, None, :] * sd[None, :, None]

    def F(UU):
        mu = np.einsum("bij,bnj->bni", G, UU)
        return Lam(mu, th)

    def resid(UU, FF):
        return (np.roll(UU, -1, axis=1) - UU + h * ((1 - tm) * FF + tm * np.roll(FF, -1, axis=1))
                + b[:, None, :] * ds[None, :, None])

    Fv = F(U); Rr = resid(U, Fv)
    nrm = np.sqrt(np.mean(Rr.reshape(B, -1) ** 2, axis=1))
    M = B * N * n
    idx = np.arange(M).reshape(B, N, n)
    idx_next = np.roll(idx, -1, axis=1)
    it = 0
    for it in range(1, maxit + 1):
        if np.all(nrm < tol):
            break
        # Jacobian blocks dF/dU (B,N,n,n) by finite differences
        Jb = np.empty((B, N, n, n))
        for j in range(n):
            d = 1e-7 * (1 + np.abs(U[..., j]))
            Up = U.copy(); Up[..., j] += d
            Jb[..., :, j] = (F(Up) - Fv) / d[..., None]
        eye = np.eye(n)
        D = -eye[None, None] + h * (1 - tm) * Jb - reg * eye[None, None]      # coefficient of U_n
        O = eye[None, None] + h * tm * np.roll(Jb, -1, axis=1)                 # coefficient of U_{n+1}
        rows = np.broadcast_to(idx[..., :, None], (B, N, n, n))
        cols_d = np.broadcast_to(idx[..., None, :], (B, N, n, n))
        cols_o = np.broadcast_to(idx_next[..., None, :], (B, N, n, n))
        J = sp.csr_matrix((np.concatenate([D.ravel(), O.ravel()]),
                           (np.concatenate([rows.ravel(), rows.ravel()]),
                            np.concatenate([cols_d.ravel(), cols_o.ravel()]))), shape=(M, M))
        dU = spla.spsolve(J.tocsc(), -Rr.ravel()).reshape(B, N, n)
        dU = np.nan_to_num(dU)
        lam = np.ones((B, 1, 1))
        for _ in range(30):
            Un = U + lam * dU
            Fn = F(Un); Rn = resid(Un, Fn)
            nn = np.sqrt(np.mean(Rn.reshape(B, -1) ** 2, axis=1))
            bad = ~(nn <= (1 - 1e-4 * lam[:, 0, 0]) * nrm) & (nrm >= tol)
            if not np.any(bad):
                break
            lam[bad] *= 0.5
        U, Fv, Rr, nrm = Un, Fn, Rn, nn
    W = -h * np.einsum("bi,bni,n->b", a, U, sd)
    mu = np.einsum("bij,bnj->bni", G, U)
    W2 = h * np.einsum("bni,bni->b", mu, Fv)
    return {"W": W, "W2": W2, "resid": nrm, "iters": it, "U": U}
