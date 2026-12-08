"""separate the linear symmetry-slope shifts of SLy4 (stress tests) from the
physically consistent EoSs, and recompute every headline number of the paper for both sets.

Stress-test models: SLy4_L106 (S<0 below 0.03 fm^-3), and SLy4_L76 (same ad hoc linear shift of S(n); kept with
the stress tests for uniformity of the classification).  Physical set: all other admissible EoSs.
Output: results/rev3_separate_stress.json
"""
from __future__ import annotations

import csv
import json
import glob
import numpy as np

from via1.provenance import RESULTS, save_json

STRESS = {"SLy4_L106", "SLy4_L76"}
INADMISSIBLE = {"IUFSU"}
N0 = 0.16


def rd(name):
    with open(RESULTS / name) as fh:
        return [r for r in csv.DictReader(l for l in fh if not l.startswith("#"))]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def split(rows, key="model"):
    phys = [r for r in rows if r[key] not in STRESS | INADMISSIBLE]
    stress = [r for r in rows if r[key] in STRESS]
    return phys, stress


def agg(rows, col, fn):
    v = [f(r[col]) for r in rows if np.isfinite(f(r[col]))]
    return fn(v) if v else None


def which(rows, col, fn):
    v = [(f(r[col]), r["model"]) for r in rows if np.isfinite(f(r[col]))]
    return fn(v) if v else None


def main():
    out = {}
    # 1. local relaxation strength, n >= n0, all regimes (maps, naive equilibrium)
    maps = []
    for p in glob.glob(str(RESULTS / "eos_map_*.csv")):
        for r in rd(p.split("results")[-1].lstrip("\\/")):
            if f(r["n"]) >= N0 - 1e-9:
                maps.append(r)
    for regime in ("cold_npemu", "transparent_npemu", "trapped"):
        rs = [r for r in maps if r["regime"] == regime and not r["model"].endswith("_tab")]
        ph, st = split(rs)
        out[f"max_dMMR_{regime}"] = dict(phys=which(ph, "dM_over_MR", max), stress=which(st, "dM_over_MR", max))
    # 2. finite-T shifted equilibrium, Q at 2 and 3 n0
    # physical set: the nine analytic EoSs of results/eos_rev5_shift_npemu.csv (rev5); stress tests: the older
    # results/eos_audit_shift_npemu.csv, which is the only file containing SLy4_L106
    sh = rd("eos_rev5_shift_npemu.csv") + [r for r in rd("eos_audit_shift_npemu.csv") if r["model"] in STRESS]
    for nn in (1.0, 2.0, 3.0):
        for Tmax in (5.0, 10.0):
            rs = [r for r in sh if abs(f(r["n_n0"]) - nn) < 1e-6 and f(r["T"]) <= Tmax]
            ph, st = split(rs)
            out[f"Qshift_min_n{nn:g}_T<={Tmax:g}"] = dict(phys=which(ph, "Q_shift", min), stress=which(st, "Q_shift", min))
            out[f"dMMRshift_max_n{nn:g}_T<={Tmax:g}"] = dict(phys=which(ph, "dMMR_shift", max),
                                                              stress=which(st, "dMMR_shift", max))
    # 3. trapped incl. muon flavour (per-model files)
    tr = []
    for p in glob.glob(str(RESULTS / "eos_audit_trapped_*.csv")):
        tr += rd(p.split("results")[-1].lstrip("\\/"))
    if tr:
        cols = [c for c in tr[0].keys()]
        out["trapped_columns"] = cols
    # 4. full-GR f-mode: the current table with the GR energy normaliser R_E (results/fullgr_rev4_modes_summary.json,
    #    run_rev4_fullgr_table.py); the earlier modes_audit_fullgr_fmode.csv had no R_E
    import json as _json
    fgs = _json.loads((RESULTS / "fullgr_rev4_modes_summary.json").read_text(encoding="utf-8"))
    fgs = fgs.get("data", fgs)
    out["fmode_GR_Qmin"] = dict(phys=[fgs["phys_Qmin"], fgs["phys_Qmin_arg"][0]], stress=[fgs["stress_Qmin"], "SLy4_L106"])
    out["fmode_GR_Fc_max"] = dict(phys=[fgs["phys_Fc_max"], fgs["phys_Fc_argmax"]], stress=[fgs["stress_Fc_max"], "SLy4_L106"])
    # 5. radial survey (stable branch, 1.2 Msun <= M, excluding last 3% in mass)
    seq = rd("modes_eos_sequences.csv")
    rad = {}
    for m in sorted(set(r["model"] for r in seq)):
        rs = [r for r in seq if r["model"] == m]
        M = np.array([f(r["M"]) for r in rs]); im = int(np.nanargmax(M)); Mmax = M[im]
        sel = [r for r in rs[: im + 1] if f(r["M"]) >= 1.2]
        far = [r for r in sel if f(r["M"]) <= 0.97 * Mmax]
        q1 = [1 / f(r["BF_R"]) for r in far if f(r["BF_R"]) > 0]
        qr_far = [1 / f(r["Brig"]) for r in far if f(r["Brig"]) > 0]
        qr_all = [1 / f(r["Brig"]) for r in sel if f(r["Brig"]) > 0]
        rad[m] = dict(QF_est=[min(q1), max(q1)] if q1 else None, Qrig_far_min=min(qr_far) if qr_far else None,
                      Qrig_all_min=min(qr_all) if qr_all else None)
    out["radial_by_model"] = rad
    # 6. bar
    bar = rd("remnant_audit_bar.csv")
    for prof in ("cold", "hot", "envelope"):
        rs = [r for r in bar if r["dM_profile"] == prof and r["amplitude"] == "Lagrangian"]
        ph, st = split(rs)
        out[f"bar_LGW_over_Edot_min_{prof}"] = dict(phys=which(ph, "LGW_over_Edot", min),
                                                     stress=which(st, "LGW_over_Edot", min),
                                                     phys_median=agg(ph, "LGW_over_Edot", lambda v: float(np.median(v))))
        out[f"bar_tau_in_ms_min_{prof}"] = dict(phys=which(ph, "tau_in_ms", min), stress=which(st, "tau_in_ms", min))
        out[f"bar_tau_sig_ms_min_{prof}"] = dict(phys=which(ph, "tau_sig_ms", min), stress=which(st, "tau_sig_ms", min))
    save_json("rev3_separate_stress.json", out, __file__, dict(STRESS=sorted(STRESS)))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
