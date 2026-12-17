"""Phase 2.4 / E1: multiharmonic forcing with a constant rate prefactor.

s = A1 sin(theta) + A2 sin(k2 theta + phi).  All ratios are in units of the LINEAR (Debye) ceiling
(pi/2) dM sum_k k A_k^2.  Reported: linear sup over gamma, nonlinear sup over library laws
(lam, gamma scan) and over flexible monotone piecewise-linear laws (Nelder-Mead, restarts),
together with the proven sphere bound sqrt(sum A^2 sum k^2 A^2), the Wirtinger chain sum k^2A^2 and the
geometric (area) ceiling, all in the same units.
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_multiharmonic
Output: results/bounds_multiharmonic.csv
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from via1.provenance import save_csv
from via1.bounds.scan import scan, factorised
from via1.bounds.rate_laws import LAWS, MURCA_C
from via1.bounds.theory import (multiharmonic_linear_ceiling, multiharmonic_sphere, multiharmonic_wirtinger,
                                area_bound)

SEED = 3
KNOTS = np.array([0.03, 0.1, 0.25, 0.5, 1.0, 2.0])
FORCINGS = [(1.0, 0.2, 2, 0.0), (1.0, 0.5, 2, 0.0), (1.0, 0.5, 2, np.pi / 2), (1.0, 1.0, 2, 0.0),
            (1.0, 1.0, 2, np.pi / 2), (1.0, 0.3, 3, 0.0), (1.0, 0.3, 3, np.pi / 2), (0.3, 1.0, 2, 0.0)]


def forcing(A1, A2, k2, ph):
    s = lambda th: A1 * np.sin(th) + A2 * np.sin(k2 * th + ph)
    sd = lambda th: A1 * np.cos(th) + k2 * A2 * np.cos(k2 * th + ph)
    th = np.linspace(0, 2 * np.pi, 20001)
    return s, sd, float(s(th).min()), float(s(th).max()), s(th[:-1])


def pwl(p):
    """Monotone piecewise-linear F with F(0)=0: slopes exp(p) on segments between knots (u>0: p[:6], u<0: p[6:])."""
    sp_, sn = np.exp(np.clip(p[:6], -8, 8)), np.exp(np.clip(p[6:], -8, 8))
    xk = np.concatenate([[0.0], KNOTS])
    yp = np.concatenate([[0.0], np.cumsum(sp_ * np.diff(xk))])
    yn = np.concatenate([[0.0], np.cumsum(sn * np.diff(xk))])
    def F(u):
        au = np.abs(u)
        fp = np.interp(au, xk, yp) + np.where(au > xk[-1], (au - xk[-1]) * sp_[-1], 0.0)
        fn = np.interp(au, xk, yn) + np.where(au > xk[-1], (au - xk[-1]) * sn[-1], 0.0)
        return np.where(u >= 0, fp, -fn)
    return F


def task(args):
    A1, A2, k2, ph = args
    s, sd, smin, smax, samp = forcing(A1, A2, k2, ph)
    A = np.zeros(k2); A[0] = A1; A[k2 - 1] += A2
    kk = np.arange(1, k2 + 1)
    norm = 0.5 * np.pi * multiharmonic_linear_ceiling(A)
    kw = dict(s=s, sdot=sd, smin=smin, smax=smax, norm=norm, N=800)
    lin = scan(factorised(lambda x: x), np.array([1.0]), lg_range=(-3, 3), n0=31, **kw)
    best_lib, best_name = -1.0, ""
    for name in ["x+x^3", "quintic", "exp(x)-1", "1-exp(-x)", "tanh", "|x|^3 sgn x", "sinh"]:
        F = (lambda x: x*(1+MURCA_C[0]*x**2+MURCA_C[1]*x**4)) if name == "quintic" else LAWS[name][0]
        o = scan(factorised(F), np.logspace(-1, 1.5, 6), lg_range=(-3, 4), n0=29, **kw)
        if o["ratio"].max() > best_lib:
            best_lib, best_name = float(o["ratio"].max()), name
    rng = np.random.default_rng(SEED + int(10 * A2) + k2 + int(ph))
    best_pwl = -1.0
    kw_s = dict(kw); kw_s["N"] = 500
    for r in range(2):
        f = lambda p: -float(scan(factorised(pwl(p)), np.array([1.0]), lg_range=(-3, 3), n0=13, refine=2, **kw_s)["ratio"][0])
        res = minimize(f, rng.normal(size=12), method="Nelder-Mead", options={"maxfev": 200, "adaptive": True})
        v = float(scan(factorised(pwl(res.x)), np.array([1.0]), lg_range=(-3, 3), n0=25, refine=3, **kw)["ratio"][0])
        if v > best_pwl:
            best_pwl, best_p = v, res.x.copy()
    # L-stable re-verification of the best piecewise-linear law (BE, N = 8000 and 16000, Richardson)
    kw_be = dict(kw); kw_be.pop("N")
    vb = [float(scan(factorised(pwl(best_p)), np.array([1.0]), lg_range=(-3, 3), n0=25, refine=3, N=Nb,
                     method="be", **kw_be)["ratio"][0]) for Nb in (8000, 16000)]
    row = {"A1": A1, "A2": A2, "k2": k2, "phi": ph,
           "linear_sup": float(lin["ratio"][0]), "library_sup": best_lib, "library_law": best_name,
           "pwl_NM_sup": best_pwl, "pwl_NM_sup_BE_richardson": 2 * vb[1] - vb[0],
           "pwl_best_params": " ".join(f"{x:.4f}" for x in best_p),
           "sphere_bound": float(multiharmonic_sphere(A, kk) / multiharmonic_linear_ceiling(A, kk)),
           "wirtinger_bound": float(multiharmonic_wirtinger(A, kk) / multiharmonic_linear_ceiling(A, kk)),
           "area_bound": float(area_bound(samp) / (0.5 * np.pi * multiharmonic_linear_ceiling(A, kk)))}
    print(row, flush=True)
    return row


def main():
    with Pool(8) as pool:
        rows = pool.map(task, FORCINGS)
    save_csv("bounds_multiharmonic.csv", rows, __file__, {"seed": SEED, "knots": KNOTS.tolist(), "N": 800,
                                                          "normalisation": "(pi/2) dM sum_k k A_k^2"})


if __name__ == "__main__":
    main()
