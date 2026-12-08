"""Adversarial search (Nelder-Mead with restarts) for state-dependent rate laws R(u, s).

Rate family (s = sin theta = strain/A, u in units of bA):
    R(u, s) = gamma0 * sum_{j=1..3} c_j exp(kappa_j s) |u|^{k_j} sgn(u) * (1 + alpha_j [u<0])
Classes
    'monotone-K'  : 0 <= kappa_j <= K   -> |R| nondecreasing in s (rates grow with density/temperature,
                                           the physical Urca case incl. suprathermal T-dependence)
    'free-K'      : -K <= kappa_j <= K  -> mixtures may be non-monotone in s (not physical for Urca)
Objective: max over gamma0 of W/W_lin, W_lin = (pi/2) Delta M A^2.
Output: results/bounds_adversarial.csv (best of each restart) and .json (best configs, re-verified at N=3000).
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_adversarial
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from via1.provenance import save_csv, save_json
from via1.bounds.scan import scan
from via1.bounds.theory import sphere_factor

SEED = 7
NPAR = 3 * 4


def unpack(x, cls, K):
    x = np.asarray(x).reshape(3, 4)
    lc = np.clip(x[:, 0], -6, 6)                       # log10 c_j
    if cls == "monotone":
        kap = K * 0.5 * (1 + np.tanh(x[:, 1]))          # [0, K]
    else:
        kap = K * np.tanh(x[:, 1])                      # [-K, K]
    kexp = 1.0 + 7.0 * 0.5 * (1 + np.tanh(x[:, 2]))     # exponent in [1, 8] (smooth at u=0)
    alpha = 10 ** np.clip(x[:, 3], -3, 3) - 1.0         # asymmetry factor (1+alpha) in [1e-3, 1e3]
    return 10 ** lc, kap, kexp, alpha


def make_rate(params):
    c, kap, kexp, alpha = params

    def make_R(G, P):
        def R(u, th):
            s = np.sin(th)
            au = np.abs(u); sg = np.sign(u)
            out = 0.0
            for j in range(3):
                out = out + c[j] * np.exp(kap[j] * s) * au ** kexp[j] * sg * np.where(u < 0, 1 + alpha[j], 1.0)
            return G * out
        return R
    return make_R


def objective(x, cls, K, N=500):
    p = unpack(x, cls, K)
    try:
        out = scan(make_rate(p), np.array([1.0]), N=N, lg_range=(-4, 4), n0=17, refine=2)
        r = float(out["ratio"][0])
    except Exception:
        return 0.0
    return -r if np.isfinite(r) else 0.0


def restart(args):
    cls, K, seed = args
    rng = np.random.default_rng(seed)
    best = None
    x0 = rng.normal(size=NPAR)
    res = minimize(objective, x0, args=(cls, K), method="Nelder-Mead",
                   options={"maxfev": 150, "xatol": 1e-3, "fatol": 1e-5, "adaptive": True})
    p = unpack(res.x, cls, K)
    # re-verify at higher resolution
    out = scan(make_rate(p), np.array([1.0]), N=3000, lg_range=(-4, 4), n0=33, refine=3)
    g0 = float(out["gamma"][0])
    row = {"class": cls, "K": K, "seed": seed, "ratio_N500": -res.fun, "ratio_N3000": float(out["ratio"][0]),
           "gamma0": g0, "nfev": res.nfev,
           "c": json.dumps(np.round(p[0], 6).tolist()), "kappa": json.dumps(np.round(p[1], 6).tolist()),
           "k_exp": json.dumps(np.round(p[2], 6).tolist()), "alpha": json.dumps(np.round(p[3], 6).tolist())}
    print(row, flush=True)
    return row


def main():
    tasks = []
    s = SEED
    for cls, K in [("monotone", 1.0), ("monotone", 3.0), ("free", 1.0), ("free", 3.0)]:
        for r in range(3):
            tasks.append((cls, K, s)); s += 1
    with Pool(11) as pool:
        rows = pool.map(restart, tasks)
    save_csv("bounds_adversarial.csv", rows, __file__, {"seed0": SEED, "maxfev": 150, "N_search": 500,
                                                         "N_verify": 3000, "family": __doc__.split("Classes")[0]})


if __name__ == "__main__":
    main()
