"""Checks on the relaxation-strength survey (reads results/eos_map_*.csv).

Per model and regime, separately for n < n0 and n >= n0 (n0 = 0.16 fm^-3):
  * max Delta M/M_R (Urca, isentropic) and where;
  * max total strength including heat exchange, (M_U - M_R,T)/M_R,T  (frozen adiabatic vs isothermal
    beta-equilibrium), an upper estimate of all local weak+thermal relaxation (stress test);
  * method consistency |dM - dM_AB|/|dM| (Schur vs A^2/|B|) and number of points with dM < 0.
Admissible = M_max >= 2.0 Msun (IUFSU flagged).
Output: results/eos_revision_round1.csv and printed summary.
"""
from __future__ import annotations

import csv
import glob
import numpy as np

from via1.provenance import save_csv, RESULTS

N0 = 0.16
INADMISSIBLE = {"IUFSU"}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def run():
    out = []
    for p in sorted(glob.glob(str(RESULTS / "eos_map_*.csv"))):
        rows = list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
        if not rows:
            continue
        model = rows[0]["model"]
        for regime in sorted(set(r["regime"] for r in rows)):
            for lab, sel in (("n<n0", lambda n: n < N0 - 1e-9), ("n>=n0", lambda n: n >= N0 - 1e-9)):
                rs = [r for r in rows if r["regime"] == regime and sel(f(r["n"]))]
                if not rs:
                    continue
                x = np.array([f(r["dM_over_MR"]) for r in rs])
                MU = np.array([f(r["M_U"]) for r in rs]); MRT = np.array([f(r["M_R_T"]) for r in rs])
                tot = (MU - MRT) / MRT
                dM = np.array([f(r["dM"]) for r in rs]); dAB = np.array([f(r["dM_AB"]) for r in rs])
                rel = np.abs(dM - dAB) / np.maximum(np.abs(dM), 1e-30)
                i = int(np.nanargmax(x)); j = int(np.nanargmax(tot))
                out.append(dict(model=model, admissible=model not in INADMISSIBLE, regime=regime, range=lab,
                                YL_at_max=rs[i]["YL"], max_dM_over_MR=x[i], n_at_max=f(rs[i]["n"]), T_at_max=f(rs[i]["T"]),
                                max_total_with_heat=tot[j], n_at_tot=f(rs[j]["n"]), T_at_tot=f(rs[j]["T"]),
                                max_method_rel_diff=float(np.nanmax(rel)), n_negative_dM=int(np.sum(dM < 0)),
                                npts=len(rs)))
    save_csv("eos_revision_round1.csv", out, __file__, dict(N0=N0))
    return out


if __name__ == "__main__":
    out = run()
    for reg in sorted(set(o["regime"] for o in out)):
        for lab in ("n<n0", "n>=n0"):
            os_ = [o for o in out if o["regime"] == reg and o["range"] == lab and o["admissible"]]
            if not os_:
                continue
            a = max(os_, key=lambda o: o["max_dM_over_MR"]); b = max(os_, key=lambda o: o["max_total_with_heat"])
            c = max(os_, key=lambda o: o["max_method_rel_diff"]); neg = sum(o["n_negative_dM"] for o in os_)
            print(f"{reg:16s} {lab:6s} Urca max {a['max_dM_over_MR']:.3f} ({a['model']}, n={a['n_at_max']:.3f}, T={a['T_at_max']})"
                  f" | +heat max {b['max_total_with_heat']:.3f} ({b['model']}, n={b['n_at_tot']:.3f}, T={b['T_at_tot']})"
                  f" | method diff max {c['max_method_rel_diff']:.2e} ({c['model']}) | dM<0 pts {neg}")
    ii = [o for o in out if not o["admissible"]]
    for o in ii:
        print("INADMISSIBLE", o["model"], o["regime"], o["range"], round(o["max_dM_over_MR"], 3), o["n_at_max"])
