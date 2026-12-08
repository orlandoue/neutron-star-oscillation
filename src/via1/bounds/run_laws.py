"""Theorem B scan: max over gamma (and nonlinearity scale lam) of W/W_lin for many rate laws.

Run:  .venv/Scripts/python -m via1.bounds.run_laws      (PYTHONPATH=src)
Output: results/bounds_laws.csv, results/bounds_laws_curves.json
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np

from via1.provenance import save_csv, save_json
from via1.bounds.rate_laws import LAWS
from via1.bounds.scan import scan, factorised

LAMS = np.unique(np.concatenate([np.logspace(-1.5, 2.0, 15), [0.25]]))
N = 1200
# lam reproducing the seed scripts' laws (seed: b = 0.25, A = 1, so u_seed = 0.25 u):
#   u+50u^3 -> x+x^3 with x = sqrt(50)*0.25 u ; mUrca/dUrca xi = 30 u_seed -> lam 7.5 ; exp(8u)-1 -> lam 2 ;
#   tanh(u/0.02) -> lam 12.5 ; dead zone d in u_seed -> lam 0.25
SEED_LAM = {"x+x^3": np.sqrt(50) * 0.25, "mUrca suprathermal": 7.5, "dUrca suprathermal": 7.5, "exp(x)-1": 2.0,
            "1-exp(-x)": 2.0, "tanh": 12.5, "dead zone 0.2": 0.25, "dead zone 0.4": 0.25, "sinh": 1.0,
            "x/(1+x^2) (non-monotone)": 1.0}
N_CHECK = 2000


def run_one(name):
    F, sign_ok, mono, note = LAWS[name]
    homog = name.startswith("|x|^") or name == "linear"
    lams = np.array([1.0]) if homog else np.unique(np.append(LAMS, SEED_LAM.get(name, 1.0)))
    out = scan(factorised(F), lams, N=N, lg_range=(-4, 5), n0=37)
    k = int(np.nanargmax(out["ratio"]))
    # convergence check of the optimum: finer trapezoid and L-stable backward Euler
    chk = scan(factorised(F), np.array([lams[k]]), N=N_CHECK, lg_range=(np.log10(out["gamma"][k]) - 0.3,
               np.log10(out["gamma"][k]) + 0.3), n0=13, refine=2)
    be = scan(factorised(F), np.array([lams[k]]), N=4 * N_CHECK, method="be",
              lg_range=(np.log10(out["gamma"][k]) - 0.3, np.log10(out["gamma"][k]) + 0.3), n0=13, refine=2)
    seed = None
    if not homog:
        j = int(np.argmin(np.abs(lams - SEED_LAM.get(name, 1.0))))
        seed = float(out["ratio"][j])
    row = {
        "law": name, "sign_ok": sign_ok, "monotone": mono,
        "ratio_max": float(chk["ratio"][0]), "ratio_max_N1200": float(out["ratio"][k]),
        "ratio_max_BE": float(be["ratio"][0]),
        "lam_at_max": float(lams[k]), "lam_seed": float(SEED_LAM.get(name, 1.0)), "gamma_at_max": float(chk["gamma"][0]),
        "ratio_seed_scale": seed if seed is not None else float(out["ratio"][0]),
        "W_minus_W2": float(chk["W_minus_W2"][0]), "orbit_resid": float(chk["resid"][0]),
        "gamma_at_grid_edge": bool(out["edge"][k]), "note": note,
    }
    curve = {"lam": lams.tolist(), "ratio": out["ratio"].tolist(), "gamma": out["gamma"].tolist()}
    print(f"{name:28s} max={row['ratio_max']:.5f} (BE {row['ratio_max_BE']:.5f}) lam={row['lam_at_max']:.3g} "
          f"gamma={row['gamma_at_max']:.3g} seed={row['ratio_seed_scale']:.4f}", flush=True)
    return row, curve


def seed_nonsign_law():
    """Seed law u+30u^2+50u^3 (seed units u_seed = 0.25 u) violates x F(x) >= 0, so the shooting bracket
    and the monotone theory do not apply. Forward-integrate with Radau for many cycles from y(0)=0 and
    report the last-cycle work (or divergence)."""
    from scipy.integrate import solve_ivp
    F = LAWS["x+30x^2+50x^3"][0]
    rows = []
    for g in np.logspace(-2, 2, 41):
        def rhs(t, z):
            u = z[0] - np.sin(t)
            return [-g * F(0.25 * u) / 0.25, -u * np.cos(t)]
        z = np.array([0.0, 0.0]); Ws = []; status = "ok"
        for n in range(30):
            sol = solve_ivp(rhs, [2 * np.pi * n, 2 * np.pi * (n + 1)], [z[0], 0.0], method="Radau", rtol=1e-9, atol=1e-12)
            if not sol.success or not np.all(np.isfinite(sol.y)) or abs(sol.y[0, -1]) > 1e3:
                status = "diverged"; break
            z = sol.y[:, -1]; Ws.append(z[1] / (np.pi / 2))
        rows.append({"gamma": g, "W_ratio_last": Ws[-1] if Ws else np.nan,
                     "W_change_last_cycle": abs(Ws[-1] - Ws[-2]) if len(Ws) > 1 else np.nan, "status": status})
    return rows


def main():
    names = [n for n in LAWS if n != "x+30x^2+50x^3"]
    nonsign = seed_nonsign_law()
    ok = [r for r in nonsign if r["status"] == "ok"]
    k = int(np.nanargmax([r["W_ratio_last"] for r in ok]))
    print("seed non-sign law:", ok[k], flush=True)
    save_csv("bounds_laws_nonsign_seed.csv", nonsign, __file__, {"law": "u+30u^2+50u^3, seed units", "cycles": 30})
    with Pool(min(10, len(names))) as pool:
        out = pool.map(run_one, names)
    rows = [o[0] for o in out]
    curves = {n: o[1] for n, o in zip(names, out)}
    params = {"N": N, "N_check": N_CHECK, "lams": LAMS.tolist(), "gamma_range": "1e-4..1e5",
              "integrator": "implicit trapezoid + shooting; BE check at 4*N_check"}
    save_csv("bounds_laws.csv", rows, __file__, params)
    save_json("bounds_laws_curves.json", curves, __file__, params)


if __name__ == "__main__":
    main()
