"""State-dependent rates: gamma = gamma(s(t)) and F = F(u, s).

Part A  factorised  R = gamma0 exp(kappa s/A) F(lam u)/lam   (s/A = sin theta)
        compared with the proven sphere factor K2(kappa) (paper/proofs/thmB.tex, Thm B').
Part B  non-factorised suprathermal Urca with density and temperature modulation:
        R = gamma0 n^{q} T^{p} u (1 + c1 xi^2 + c2 xi^4 + c3 xi^6),  xi = lam u / T,
        n = e^{s}, T = e^{tT s} (adiabatic), s = A_phys sin theta  (A_phys = amplitude of log density).
        mUrca: p = 6, q = 2/3 ; dUrca: p = 4, q = 1/3   [ASSUMED exponents: Fermi-liquid scaling
        of the net rate prefactor lambda ~ n^q T^p; to be confirmed by the microphysics phase].
        tT = (d ln T / d ln n)_S in {1/3, 2/3}  [ASSUMED range for degenerate npe matter].
Part C  symmetric (non-monotone in s) modulation gamma = gamma0 exp(q (2 sin^2 theta - 1)),
        which a physical rate law cannot have but which shows the sharp geometric limit 8/pi.

Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_stategamma
Output: results/bounds_stategamma_A.csv, _B.csv, _C.csv
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from via1.provenance import save_csv
from via1.bounds.rate_laws import LAWS, MURCA_C, DURCA_C
from via1.bounds.scan import scan
from via1.bounds.theory import sphere_factor_exp, wirtinger_factor_exp, sphere_factor

N = 600
KAPPAS = [-3.0, -1.0, 0.5, 1.0, 2.0, 3.0]
LAWS_A = ["linear", "x+x^3", "mUrca suprathermal", "exp(x)-1", "1-exp(-x)", "|x|^3 sgn x"]   # sublinear laws omitted (non-smooth: slow fallback)
LAMS = np.logspace(-1, 2, 6)


def task_A(args):
    law, kappa = args
    F = LAWS[law][0]
    homog = law.startswith("|x|^") or law == "linear"
    lams = np.array([1.0]) if homog else LAMS

    def make_R(G, P):
        return lambda u, th: G * np.exp(kappa * np.sin(th)) * F(P * u) / P
    out = scan(make_R, lams, N=N, lg_range=(-4, 4), n0=25, refine=2)
    k = int(np.nanargmax(out["ratio"]))
    K2 = float(sphere_factor_exp(np.array([kappa]))[0])
    return {"law": law, "kappa": kappa, "ratio_max": float(out["ratio"][k]), "lam_at_max": float(lams[k]),
            "gamma0_at_max": float(out["gamma"][k]), "K2_sphere_bound": K2,
            "K_wirtinger_bound": float(wirtinger_factor_exp(np.array([kappa]))[0]),
            "ratio_over_K2": float(out["ratio"][k]) / K2, "edge": bool(out["edge"][k]),
            "W_minus_W2": float(out["W_minus_W2"][k])}


def task_B(args):
    kind, A, tT = args
    p, q, (c1, c2, c3) = (6.0, 2.0 / 3.0, MURCA_C) if kind == "mUrca" else (4.0, 1.0 / 3.0, (*DURCA_C, 0.0))

    def make_R(G, P):
        def R(u, th):
            s = A * np.sin(th)
            T = np.exp(tT * s)
            xi = P * u / T
            return G * np.exp(q * s) * T ** p * u * (1 + xi*xi*(c1 + xi*xi*(c2 + c3*xi*xi)))
        return R
    lams = np.logspace(-1, 2.3, 12)
    out = scan(make_R, lams, N=N, lg_range=(-5, 5), n0=31, refine=3)
    k = int(np.nanargmax(out["ratio"]))
    # sub-thermal (lam -> 0) limit is the factorised case with kappa = (q + p tT) A
    kap = (q + p * tT) * A
    return {"rate": kind, "A_phys": A, "tT": tT, "kappa_subthermal": kap,
            "ratio_max": float(out["ratio"][k]), "lam_at_max": float(lams[k]),
            "gamma0_at_max": float(out["gamma"][k]), "ratio_smallest_lam": float(out["ratio"][0]),
            "K2_subthermal": float(sphere_factor_exp(np.array([kap]))[0]), "edge": bool(out["edge"][k])}


def task_C(qq):
    mod = lambda th: np.exp(qq * (2 * np.sin(th) ** 2 - 1))
    out = scan(lambda G, P: (lambda u, th: G * mod(th) * u), np.array([1.0]), N=2000,
               lg_range=(-8, 4), n0=37, refine=3)
    return {"q": qq, "max_over_min_gamma": float(np.exp(2 * qq)), "ratio_max": float(out["ratio"][0]),
            "gamma0_at_max": float(out["gamma"][0]), "K2_sphere_bound": float(sphere_factor(mod)),
            "geometric_limit_8_over_pi": 8 / np.pi}


def main():
    tasksA = [(l, k) for l in LAWS_A for k in KAPPAS]
    tasksB = [(kind, A, tT) for kind in ["mUrca", "dUrca"] for A in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
              for tT in [1 / 3, 2 / 3]]
    tasksC = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
    import sys
    only_A = "--only-A" in sys.argv
    with Pool(2) as pool:
        if only_A:
            rA = pool.map(task_A, tasksA)
            save_csv("bounds_stategamma_A.csv", rA, __file__, {"N": N, "lams": LAMS.tolist(), "kappas": KAPPAS})
            return
        rC = pool.map(task_C, tasksC)
        save_csv("bounds_stategamma_C.csv", rC, __file__, {"N": 2000})
        for r in rC:
            print(r, flush=True)
        rB = pool.map(task_B, tasksB)
        save_csv("bounds_stategamma_B.csv", rB, __file__, {"N": N, "assumed_exponents": "mUrca n^(2/3)T^6, dUrca n^(1/3)T^4"})
        for r in rB:
            print(r, flush=True)
        rA = pool.map(task_A, tasksA)
        save_csv("bounds_stategamma_A.csv", rA, __file__, {"N": N, "lams": LAMS.tolist(), "kappas": KAPPAS})
        for r in rA:
            print(r, flush=True)


if __name__ == "__main__":
    main()
