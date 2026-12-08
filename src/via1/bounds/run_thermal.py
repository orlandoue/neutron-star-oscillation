"""Phase 2.5 / E4: thermal feedback over many cycles.

Dimensionless element (a = b = 1, omega = 1, s = sin theta):
    dy/dtheta = -gamma(T, s) F(u),  gamma = g0 (T/T0)^p exp(p tT A s)   (adiabatic T oscillation optional)
    dT/dtheta = h * u * gamma F(u)    (heating by the entropy production; no cooling)
Integrated forward (implicit trapezoid for y, T explicit; N steps per cycle).
Per cycle n: W_n = -oint u s' dtheta, compared with W_lin = pi/2 and with the defect bound of Prop. E4.
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_thermal
Output: results/bounds_thermal.csv (summary per scenario), results/bounds_thermal_cycles.json (W_n series)
"""
from __future__ import annotations

import numpy as np

from via1.provenance import save_csv, save_json
from via1.bounds.rate_laws import murca

N = 600
H = 2 * np.pi / N


def simulate(F, g0, p, h, ncyc, kappa_ad=0.0):
    y = 0.0; T = 1.0
    th = 0.0
    out = []
    u = y - np.sin(th)
    for n in range(ncyc):
        W = 0.0; T_start = T
        gam_hist = []
        u0 = u
        for k in range(N):
            th0 = n * 2 * np.pi + k * H; th1 = th0 + H
            gam0 = g0 * T ** p * np.exp(kappa_ad * np.sin(th0))
            r0 = gam0 * F(u)
            # predictor for T at the end of the step (explicit), then implicit trapezoid for u
            T1 = T + H * h * max(u * r0, 0.0)
            gam1 = g0 * T1 ** p * np.exp(kappa_ad * np.sin(th1))
            c = u - 0.5 * H * r0 - (np.sin(th1) - np.sin(th0))
            lo, hi = min(0.0, c), max(0.0, c)
            for _ in range(200):           # bisection (robust, scalar)
                mid = 0.5 * (lo + hi)
                if mid + 0.5 * H * gam1 * F(mid) - c > 0:
                    hi = mid
                else:
                    lo = mid
                if hi - lo < 1e-15:
                    break
            u1 = 0.5 * (lo + hi)
            r1 = (c - u1) / (0.5 * H)
            T = T + 0.5 * H * h * (max(u * r0, 0.0) + max(u1 * r1, 0.0))
            W += 0.5 * H * (-u * np.cos(th0) - u1 * np.cos(th1))
            gam_hist.append(gam0)
            u = u1
        g = np.array(gam_hist)
        out.append({"cycle": n, "W_ratio": W / (np.pi / 2), "T_start": T_start, "T_end": T,
                    "gamma_mean": float(g.mean()), "gamma_max_over_min": float(g.max() / g.min()),
                    "omega_tau_eff": float(1.0 / g.mean()), "du": float(u - u0)})
    return out


def main():
    scen = [("linear, slow heating", lambda x: x, 0.3, 6.0, 0.003, 300, 0.0),
            ("linear, fast heating", lambda x: x, 0.02, 6.0, 0.05, 150, 0.0),
            ("mUrca lam=10, fast heating", lambda x: murca(10 * x) / 10, 0.02, 6.0, 0.05, 150, 0.0),
            ("linear, fast heating + adiabatic T osc kappa=0.5", lambda x: x, 0.02, 6.0, 0.05, 150, 0.5)]
    rows, series = [], {}
    for name, F, g0, p, h, ncyc, kap in scen:
        o = simulate(F, g0, p, h, ncyc, kap)
        w = np.array([c["W_ratio"] for c in o[1:]])
        cum = float(np.sum([c["W_ratio"] for c in o]))
        rows.append({"scenario": name, "g0": g0, "p": p, "h": h, "ncycles": ncyc, "kappa_adiabatic": kap,
                     "max_cycle_W_ratio": float(w.max()), "cycle_of_max": int(np.argmax(w)) + 1,
                     "cum_W_over_ncyc_Wlin": cum / ncyc, "T_final": o[-1]["T_end"],
                     "max_gamma_drift_per_cycle": float(max(c["T_end"] / c["T_start"] for c in o) ** p)})
        series[name] = o
        print(rows[-1], flush=True)
    save_csv("bounds_thermal.csv", rows, __file__, {"N": N})
    save_json("bounds_thermal_cycles.json", series, __file__, {"N": N})


if __name__ == "__main__":
    main()
