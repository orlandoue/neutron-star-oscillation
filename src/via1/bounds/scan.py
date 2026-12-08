"""Vectorised maximisation of W/W_lin over the rate prefactor gamma (and a law parameter)."""
from __future__ import annotations

import numpy as np

from .onezone import periodic_orbit, sine, W_LIN
from .collocation import periodic_orbit_colloc

COLLOC_TOL = 1e-9


def _eval(make_R, G, P, N, s, sdot, smin, smax, method, solver="hybrid"):
    """Periodic orbit for a batch.  'hybrid': global collocation-Newton (fast); batch elements
    where it does not converge (non-smooth laws, e.g. |u|^k with k<1 or jumps) are recomputed
    with the robust per-step shooting solver (identical discrete scheme)."""
    G = np.asarray(G, float); P = np.asarray(P, float)
    if solver == "shoot":
        R = make_R(G, P)
        return periodic_orbit(R, s, sdot, N=N, batch_shape=G.shape, smin=smin, smax=smax, method=method)
    Gc = G[..., None]; Pc = P[..., None]
    res = periodic_orbit_colloc(make_R(Gc, Pc), s, sdot, N=N, batch_shape=G.shape, method=method)
    bad = ~(res["resid"] < COLLOC_TOL)
    out = {"W": res["W"].copy(), "W2": res["W2"].copy(), "resid": res["resid"].copy(), "fallback": bad}
    if np.any(bad):
        Gb, Pb = G[bad], P[bad]
        r2 = periodic_orbit(make_R(Gb, Pb), s, sdot, N=N, batch_shape=Gb.shape, smin=smin, smax=smax,
                            method=method)
        out["W"][bad] = r2["W"]; out["W2"][bad] = r2["W2"]; out["resid"][bad] = r2["resid"]
    return out


def scan(make_R, params, lg_range=(-4.0, 4.0), n0=33, refine=3, N=1000, s=None, sdot=None,
         smin=-1.0, smax=1.0, norm=W_LIN, method="trap"):
    """For each value p in `params` (1-D array), maximise W/norm over gamma.

    make_R(G, P) -> callable R(u, theta); G, P arrays of identical shape (batch).
    Returns dict of arrays (per p): ratio, gamma, plus diagnostics of the best point.
    """
    if s is None:
        s, sdot = sine()
    params = np.atleast_1d(np.asarray(params, dtype=float))
    lg = np.linspace(*lg_range, n0)
    LG, P = np.meshgrid(lg, params)                     # shape (np, n0)
    res = _eval(make_R, 10.0 ** LG, P, N, s, sdot, smin, smax, method)
    r = res["W"] / norm
    i = np.nanargmax(r, axis=1)
    best = r[np.arange(len(params)), i]
    glb = LG[np.arange(len(params)), i]
    dl = lg[1] - lg[0]
    for _ in range(refine):
        off = np.linspace(-dl, dl, 13)
        LG2 = glb[:, None] + off[None, :]
        P2 = np.repeat(params[:, None], len(off), axis=1)
        res2 = _eval(make_R, 10.0 ** LG2, P2, N, s, sdot, smin, smax, method)
        r2 = res2["W"] / norm
        j = np.nanargmax(r2, axis=1)
        cand = r2[np.arange(len(params)), j]
        upd = cand > best
        best = np.where(upd, cand, best)
        glb = np.where(upd, LG2[np.arange(len(params)), j], glb)
        dl = off[1] - off[0]
    # diagnostics at the optimum
    resb = _eval(make_R, 10.0 ** glb, params.copy(), N, s, sdot, smin, smax, method)
    return {
        "param": params, "ratio": resb["W"] / norm, "gamma": 10.0 ** glb,
        "W_minus_W2": resb["W"] - resb["W2"], "resid": resb["resid"],
        "edge": (glb <= lg_range[0] + 1e-9) | (glb >= lg_range[1] - 1e-9),
    }


def factorised(F, modulation=None):
    """make_R for R = gamma * mod(theta) * F(P u)/P."""
    if modulation is None:
        return lambda G, P: (lambda u, th: G * F(P * u) / P)
    return lambda G, P: (lambda u, th: G * modulation(th) * F(P * u) / P)
