"""Phase 2.7: convergence of the integrators in dt and in the number of cycles.

(a) dt: implicit trapezoid (order 2) and backward Euler (order 1), both via collocation (periodic fixed
    point of the discrete scheme) and checked against the shooting solver; reference values: exact linear
    formula, or scipy Radau (rtol 1e-11) integrated for many cycles.
(b) cycles: forward integration from y(0) = 0 with Radau; |W_n - W_periodic| vs cycle n.
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_convergence
Output: results/bounds_convergence.csv
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from via1.provenance import save_csv
from via1.bounds.collocation import periodic_orbit_colloc
from via1.bounds.onezone import periodic_orbit, sine
from via1.bounds.rate_laws import murca
from via1.bounds.theory import linear_W

CASES = {
    "linear g=0.3": (lambda u, th: 0.3 * u),
    "mUrca lam=10 g=0.3": (lambda u, th: 0.3 * murca(10 * u) / 10),
    "exp(0.8 s)(u+u^3) g=1": (lambda u, th: np.exp(0.8 * np.sin(th)) * (u + u ** 3)),
}


def radau_cycles(R, ncyc=40):
    def rhs(t, z):
        u = z[0] - np.sin(t)
        return [-R(u, t), -u * np.cos(t)]
    z = np.array([0.0, 0.0]); Ws = []
    for n in range(ncyc):
        sol = solve_ivp(rhs, [2 * np.pi * n, 2 * np.pi * (n + 1)], [z[0], 0.0], method="Radau", rtol=1e-11, atol=1e-13)
        z = sol.y[:, -1]; Ws.append(z[1] / (np.pi / 2))
    return np.array(Ws)


def main():
    s, sd = sine()
    rows = []
    for name, R in CASES.items():
        Wc = radau_cycles(R)
        ref = linear_W(0.3) / (np.pi / 2) if name.startswith("linear") else Wc[-1]
        for n in [1, 2, 3, 5, 10, 20, 40]:
            rows.append({"case": name, "test": "cycles(Radau from y0=0)", "N_or_cycle": n,
                         "W_ratio": float(Wc[n - 1]), "abs_err": float(abs(Wc[n - 1] - ref)), "observed_order": float("nan")})
        for method in ["trap", "be"]:
            prev = None
            for N in [125, 250, 500, 1000, 2000, 4000, 8000]:
                c = periodic_orbit_colloc(lambda u, th: R(u, th), s, sd, N=N, method=method)
                W = float(c["W"]) / (np.pi / 2)
                err = abs(W - ref)
                order = np.log2(prev / err) if (prev is not None and err > 0) else np.nan
                rows.append({"case": name, "test": f"dt {method} (collocation)", "N_or_cycle": N, "W_ratio": W,
                             "abs_err": float(err), "observed_order": float(order)})
                prev = err
        o = periodic_orbit(lambda u, th: R(u, th), s, sd, N=2000)
        c = periodic_orbit_colloc(lambda u, th: R(u, th), s, sd, N=2000)
        rows.append({"case": name, "test": "shooting vs collocation N=2000", "N_or_cycle": 2000,
                     "W_ratio": float(o["W"]) / (np.pi / 2), "abs_err": float(abs(o["W"] - c["W"]) / (np.pi / 2)),
                     "observed_order": float("nan")})
        print(name, "ref", ref, flush=True)
    for r in rows:
        print(r)
    save_csv("bounds_convergence.csv", rows, __file__, {"radau_rtol": 1e-11, "cycles": 40})


if __name__ == "__main__":
    main()
