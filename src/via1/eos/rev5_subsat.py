"""sub-saturation relaxation strength with an error bar and a refined density grid.

Same tables, physics, moduli and quality flags as src/via1/eos/rev4_subsat.py (functions reused unchanged); this
script (i) uses a dense grid, 41 log-spaced densities on [0.02, 0.16] fm^-3 plus 17 log-spaced points within
|ln(n/n_u)| <= 0.4 of the uniform-matter boundary n_u(T) of each table, and (ii) reports, at every point, the
error-bar value dM_hi = max(|dM_Schur|, |dM_AB|, |dM(rel=0.01)|, |dM(rel=0.1)|) and dM_hi/M_R, and Q_loc from it.
Summary: max over ALL points (reliable or not) of dM_hi/M_R, the same over reliable points only, and counts.

    VIA1_COMPOSE_DIR=... VIA1_TNTYST_DIR=... PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev5_subsat
Output: results/eos_rev5_subsat.csv, results/eos_rev5_subsat_summary.json (+ rev4 csv re-analysed in the summary)
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .compose import CompOSEMatter
from .rev4_subsat import compo_fractions, boundary, point, TS, RELS
from ..provenance import RESULTS, save_csv, save_json

NBASE = np.geomspace(0.02, 0.16, 41)


def tables():
    """As rev4_subsat.tables, but a table also counts as present if only its parsed cache (thermo.npz, written by
    compose.load_table) and the grid files eos.t/eos.nb/eos.yq are there (eos.thermo itself may have been removed)."""
    import os
    out = {}
    cd = os.environ.get("VIA1_COMPOSE_DIR", "")
    for nm in ("sfho", "dd2"):
        d = Path(cd) / nm if cd else None
        if d and ((d / "eos.thermo").exists() or (d / "thermo.npz").exists()) and (d / "eos.t").exists():
            out[nm] = (nm, cd)
    td = os.environ.get("VIA1_TNTYST_DIR", "")
    if td and (Path(td) / "3D" / "eos.thermo").exists():
        out["tntyst"] = ("3D", td)
    return out


def qloc(MR, dM):
    return 2 * np.sqrt(MR * (MR + dM)) / dM if dM > 0 else np.inf


def hi(r):
    return max(abs(r["dM"]), abs(r["dM_AB"]), abs(r["dM_rel001"]), abs(r["dM_rel01"]))


def summarise(rows, tag):
    for r in rows:
        r["dM_hi"] = hi(r); r["dMhi_over_MR"] = r["dM_hi"] / r["M_R"]; r["Qloc_hi"] = qloc(r["M_R"], r["dM_hi"])
    b = max(rows, key=lambda r: r["dMhi_over_MR"])
    rel = [r for r in rows if r["reliable"] in (True, "True")]
    br = max(rel, key=lambda r: r["dMhi_over_MR"])
    bc = max(rows, key=lambda r: r["dM_over_MR"])
    pick = lambda r: dict(eos=r["eos"], T=float(r["T"]), n=float(r["n"]), dM_over_MR=float(r["dM_over_MR"]),
                          dMhi_over_MR=float(r["dMhi_over_MR"]), Qloc_hi=float(r["Qloc_hi"]),
                          reliable=str(r["reliable"]), near_boundary=str(r["near_boundary"]),
                          AB_vs_schur=float(r["AB_vs_schur"]))
    return dict(tag=tag, n_points=len(rows), n_unreliable=len(rows) - len(rel),
                n_near_boundary=int(sum(str(r["near_boundary"]) == "True" for r in rows)),
                n_AB_gt_10pct=int(sum(float(r["AB_vs_schur"]) >= 0.1 for r in rows)),
                max_central=pick(bc), max_errorbar_all=pick(b), max_errorbar_reliable=pick(br),
                Qloc_min_errorbar_all=float(min(r["Qloc_hi"] for r in rows)))


def run():
    tabs = tables()
    rows = []
    for nm, (tname, base) in tabs.items():
        m = CompOSEMatter(tname, "npe", base=base); m.jac = "fd"
        comp = compo_fractions(Path(base) / tname)
        for T in TS:
            k = int(np.argmin(np.abs(np.log(comp["T"]) - np.log(T))))
            br, nu = boundary(m, comp, k, float(comp["T"][k]))
            grid = list(NBASE)
            if np.isfinite(nu):
                grid += list(nu * np.exp(np.linspace(-0.4, 0.4, 17)))
            grid = sorted({round(float(g), 6) for g in grid if 0.02 <= g <= 0.16})
            for n in grid:
                try:
                    r = point(m, n, T)
                except Exception as e:
                    print("skip", nm, T, n, repr(e)); continue
                near = bool(np.isfinite(nu) and abs(np.log(n / nu)) < 0.2)
                r = dict(eos=nm, T=T, n=n, n_uniform=nu, near_boundary=near,
                         reliable=bool(r["rel_spread"] < 0.1 and r["AB_vs_schur"] < 0.1 and not near), **r)
                rows.append(r)
            print(nm, T, "n_u", nu, len(rows), flush=True)
    s_new = summarise(rows, "rev5 dense grid")
    with open(RESULTS / "eos_rev4_micro_subsat.csv") as fh:
        old = [dict(r) for r in csv.DictReader(l for l in fh if not l.startswith("#"))]
    for r in old:
        for k in ("T", "n", "dM", "dM_AB", "dM_rel001", "dM_rel01", "M_R", "dM_over_MR", "AB_vs_schur"):
            r[k] = float(r[k])
    s_old = summarise(old, "rev4 grid (results/eos_rev4_micro_subsat.csv)")
    save_csv("eos_rev5_subsat.csv", rows, __file__, dict(T=TS, rels=RELS, grid="41 log nodes + 17 around n_u",
                                                         errorbar="max(|Schur|,|AB|,|rel 0.01|,|rel 0.1|)"))
    summ = dict(rev5=s_new, rev4=s_old)
    save_json("eos_rev5_subsat_summary.json", summ, __file__, dict(method="rev4_subsat.point/boundary"))
    import json
    print(json.dumps(summ, indent=1, default=float))
    return summ


if __name__ == "__main__":
    run()
