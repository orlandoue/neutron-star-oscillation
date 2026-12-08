"""script-generated last column of Table II (tab:adm) and the PRD-cap
ratios over the density region where the cap is active.

    VIA1_TNTYST_DIR=<dir> VIA1_COMPOSE_DIR=<dir> PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev5_table2

(1) Cold beta-equilibrium Delta M at n = 2 n_sat = 0.30 fm^-3 (n_sat = 0.15), computed DIRECTLY at that density
    (no interpolation of the cached grids, which have no node at 0.30; the cached-grid interpolation is reported as a
    cross-check) for
      set "npemu9"  : the nine physically consistent analytic EoSs, npe mu (SLy4, DD2, NL3, NL3wr_0.03, NL3wr_0.06,
                      FSU2, FSU2wr_0.02/0.04/0.06);
      set "all11"   : the same nine plus the two CompOSE tables SFHo and HS(DD2), also npe mu since rev7 (muons
                      added to the hadronic part of the tables by rev7_compose_npemu; T = 0.2 MeV, the lowest
                      temperature whose FD stencil stays inside the table; until rev6 these two were npe).
    Ratios Delta M_prescription / Delta M_EoS: the range [dM/max, dM/min]; lower ends rounded DOWN, upper ends UP
    (3 significant figures below 10, integers above).
(2) PRD causality cap (results/eos_rev3_tntyst_cap.csv, c_max = 0.99, TNTYST cold part, exact nodes every 0.05 n_sat)
    divided by
      (a) TNTYST npe mu Delta M (rev4_tntyst_npemu machinery: same nine interpolation variants and FD steps;
          bound_all = max over all variants of max(|dM_schur|, |dM_AB|); bound_sane = variants with M_R within 5%
          of the central one; central = nd3_all, rel = 0.01) on x = n/n_sat in {x_h, 1.85, ..., 3.0},
          x_h = 1.8147 = onset of the region where the uncapped zeta/tau of all PRD runs exceeds the cap;
      (b) the largest Delta M of the eleven physically consistent EoSs at the same densities.
    Reported: the ratio at 2 n_sat and the MINIMUM over the active region x_h <= x <= 3.
Outputs: results/eos_rev5_table2.json, results/eos_rev5_table2_col4.tex, results/eos_rev5_cap_active.csv
"""
from __future__ import annotations
import csv
import math
import os
import numpy as np
from ..provenance import RESULTS, save_json, save_csv

NSAT = 0.15
N2 = 2 * NSAT
ANALYTIC9 = ["SLy4", "DD2", "NL3", "NL3wr_0.03", "NL3wr_0.06", "FSU2", "FSU2wr_0.02", "FSU2wr_0.04", "FSU2wr_0.06"]
TABLES = ["SFHo_tab", "DD2_tab"]
X_H = 1.814671749640445          # results/eos_rev3_tntyst_cap_summary.json, x_h
XS = [X_H] + [round(x, 2) for x in np.arange(1.85, 3.0001, 0.05)]


def floor_sig(x):
    if x >= 10:
        return float(math.floor(x))
    e = math.floor(math.log10(x)) - 2
    return math.floor(x / 10 ** e) * 10 ** e


def ceil_sig(x):
    if x >= 10:
        return float(math.ceil(x))
    e = math.floor(math.log10(x)) - 2
    return math.ceil(x / 10 ** e) * 10 ** e


def cr_dM_both():
    """Implied Delta M of the C&R PRL runs at 2 n_sat, two estimates:
    'zeta_hat' = zeta_hat * 2 omega with the quoted peak values (results/eos_CR_translation.csv, dM_implied);
    'prl'      = the PRL closed formula for zeta/tau at 2 n_sat (results/sims_audit_limiter_summary.json,
                 data.prl['SLy4|T0|<case>'].at_2nsat; EoS-independent at 2 n_sat).
    The column of Table II uses the conservative (smaller) numerator, min of the two."""
    import json
    with open(RESULTS / "eos_CR_translation.csv") as fh:
        rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    lim = json.loads((RESULTS / "sims_audit_limiter_summary.json").read_text(encoding="utf-8"))["data"]["prl"]
    out = {}
    for c in ("low", "medium", "high"):
        zh = float(next(r for r in rows if r["case"] == c)["dM_implied"])
        prl = float(lim[f"SLy4|T0|{c}"]["at_2nsat"])
        out[c] = dict(zeta_hat=zh, prl=prl, used=min(zh, prl), used_from="prl" if prl < zh else "zeta_hat")
    return out


def cr_dM():
    return {c: v["used"] for c, v in cr_dM_both().items()}


_M = {}


def eos_dM(name, n):
    """Cold beta-equilibrium (Delta M, M_R) at n.  Analytic EoSs: npe mu at T = 0.  CompOSE tables:
    npe mu with muons added to the hadronic part of the table (rev7_compose_npemu), at its 'cold' temperature
    T_COLD = 0.2 MeV."""
    if name not in _M:
        if name in TABLES:
            from .rev7_compose_npemu import get
            _M[name] = get(name, "npemu")
        else:
            from .tables import get_matter
            _M[name] = get_matter(name, "npemu")
    m = _M[name]
    if name in TABLES:
        from .rev7_compose_npemu import T_COLD
        o = m.moduli(n, T_COLD)
    else:
        o = m.moduli(n, 0.0)
    return float(o["dM"]), float(o["M_R"])


def grid_interp(name, n):
    """Cross-check of eos_dM from cached grids: eos_tab_cold_npemu_<EoS>.csv (analytic), or the rev7 CompOSE npe mu
    map at T_COLD (eos_rev7_compose_npemu_maps.csv, n0 = 0.16 fm^-3) for the tables."""
    if name in TABLES:
        with open(RESULTS / "eos_rev7_compose_npemu_maps.csv") as fh:
            rows = [r for r in csv.DictReader(l for l in fh if not l.startswith("#"))
                    if r["model"] == name and r["regime"] == "npemu" and abs(float(r["T"]) - 0.2) < 1e-9]
        nn = np.array([0.16 * float(r["n_n0"]) for r in rows]); dm = np.array([float(r["dM"]) for r in rows])
    else:
        with open(RESULTS / f"eos_tab_cold_npemu_{name}.csv") as fh:
            rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
        nn = np.array([float(r["n"]) for r in rows]); dm = np.array([float(r["dM"]) for r in rows])
    o = np.argsort(nn)
    return float(np.interp(np.log(n), np.log(nn[o]), dm[o]))


def cap_at(x):
    with open(RESULTS / "eos_rev3_tntyst_cap.csv") as fh:
        rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    xx = np.array([float(r["x"]) for r in rows]); cc = np.array([float(r["cap_099"]) for r in rows])
    return float(np.interp(x, xx, cc))


def tntyst_active():
    from .rev4_tntyst_npemu import TNTYSTnpemu, VARIANTS, RELS, one_point
    base = os.environ.get("VIA1_TNTYST_DIR", "")
    rows = []
    for v in VARIANTS:
        kw = {k: val for k, val in v.items() if k != "tag"}
        m = TNTYSTnpemu("npemu", base=base, **kw)
        for x in XS:
            for rel in RELS:
                if v["tag"] != "nd3_all" and rel not in (0.01, 0.05):
                    continue
                try:
                    r = one_point(m, x * NSAT, rel)
                except ValueError as e:
                    print("skip", v["tag"], x, rel, e); continue
                rows.append(dict(variant=v["tag"], x=x, n=x * NSAT, rel=rel, M_R=r["M_R"], dM=r["dM"], dM_AB=r["dM_AB"]))
    out = []
    for x in XS:
        sel = [r for r in rows if r["x"] == x]
        c = [r for r in sel if r["variant"] == "nd3_all" and r["rel"] == 0.01][0]
        sane = [r for r in sel if abs(r["M_R"] / c["M_R"] - 1) < 0.05]
        b = lambda rs: max(max(abs(r["dM"]), abs(r["dM_AB"])) for r in rs)
        out.append(dict(x=x, n=x * NSAT, central=c["dM"], bound_all=b(sel), bound_sane=b(sane), M_R=c["M_R"]))
    return out, rows


def build():
    dCR = cr_dM()
    # ---------------- (1) EoS Delta M at 2 n_sat
    eos = {}
    for name in ANALYTIC9 + TABLES:
        dm, mr = eos_dM(name, N2)
        eos[name] = dict(dM=dm, M_R=mr, regime="npemu", T=0.2 if name in TABLES else 0.0,
                         grid_interp=grid_interp(name, N2))
        print(name, eos[name], flush=True)
    sets = {"npemu9": ANALYTIC9, "all11": ANALYTIC9 + TABLES}
    col = {}
    for sname, names in sets.items():
        vals = {k: eos[k]["dM"] for k in names}
        lo_name, hi_name = min(vals, key=vals.get), max(vals, key=vals.get)
        lo, hi = vals[lo_name], vals[hi_name]
        s = dict(min=dict(model=lo_name, dM=lo), max=dict(model=hi_name, dM=hi))
        for c, d in dCR.items():
            s[c] = dict(dM=d, ratio_lo=d / hi, ratio_hi=d / lo, lo_rounded_down=floor_sig(d / hi),
                        hi_rounded_up=ceil_sig(d / lo))
        col[sname] = s
    # ---------------- (2) PRD cap over the active region
    act, raw = tntyst_active()
    phys = []
    for a in act:
        dms = {k: eos_dM(k, a["n"])[0] for k in ANALYTIC9 + TABLES}
        k = max(dms, key=dms.get)
        cap = cap_at(a["x"])
        a.update(cap=cap, max11_model=k, max11_dM=dms[k], ratio_bound_all=cap / a["bound_all"],
                 ratio_bound_sane=cap / a["bound_sane"], ratio_central=cap / a["central"], ratio_max11=cap / dms[k])
        print({kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in a.items()}, flush=True)
        phys.append(a)
    i2 = [a for a in act if abs(a["x"] - 2.0) < 1e-9][0]
    capsum = dict(
        cap_at_2nsat=i2["cap"],
        at_2nsat=dict(ratio_bound_all=i2["ratio_bound_all"], ratio_bound_sane=i2["ratio_bound_sane"],
                      ratio_central=i2["ratio_central"], ratio_max11=i2["ratio_max11"], max11_model=i2["max11_model"]),
        min_active={k: dict(value=min(a[k] for a in act), x=min(act, key=lambda a: a[k])["x"])
                    for k in ("ratio_bound_all", "ratio_bound_sane", "ratio_central", "ratio_max11")},
        cap_range_active=[min(a["cap"] for a in act), max(a["cap"] for a in act)],
        x_h=X_H)
    for k, v in list(capsum["min_active"].items()):
        v["rounded_down"] = floor_sig(v["value"]) if v["value"] < 100 else math.floor(v["value"] / 10) * 10
    for k in ("ratio_bound_all", "ratio_max11"):
        v = capsum["at_2nsat"][k]
        capsum["at_2nsat"][k + "_rounded_down"] = floor_sig(v) if v < 100 else math.floor(v / 100) * 100
    save_csv("eos_rev5_cap_active.csv", act, __file__, dict(variants="rev4_tntyst_npemu.VARIANTS", x=XS))
    # ---------------- tex column (set all11 = the 11 physically consistent EoSs)
    s = col["all11"]
    f = lambda v: (f"{v:.0f}" if v >= 10 else f"{v:.3g}")
    lines = [f"C\\&R PRL, {c} & {f(s[c]['lo_rounded_down'])}--{f(s[c]['hi_rounded_up'])}" for c in dCR]
    cm = capsum["min_active"]["ratio_max11"]["rounded_down"]
    lines.append(f"C\\&R PRD cap & $\\ge{f(cm)}$")
    tex = ("% Generated by src/via1/eos/rev5_table2.py -- column 'div Delta M this work' of tab:adm (set: eleven\n"
           "% physically consistent EoSs, cold beta equilibrium at 2 n_sat = 0.30 fm^-3; lower ends rounded down).\n"
           + "\n".join(lines) + "\n")
    (RESULTS / "eos_rev5_table2_col4.tex").write_text(tex, encoding="utf-8")
    summ = dict(eos_at_2nsat=eos, column=col, cap=capsum, cr_numerators=cr_dM_both())
    save_json("eos_rev5_table2.json", summ, __file__,
              dict(n=N2, nsat=NSAT, rounding="lower ends down, upper ends up; 3 s.f. below 10, integers above"))
    print(tex)
    return summ


def _tables_available():
    """The script needs the CompOSE tables (VIA1_COMPOSE_DIR: sfho/, hs_dd2/) and TNTYST (VIA1_TNTYST_DIR)."""
    from pathlib import Path
    missing = []
    cdir, tdir = os.environ.get("VIA1_COMPOSE_DIR", ""), os.environ.get("VIA1_TNTYST_DIR", "")
    if not cdir or not (Path(cdir) / "sfho" / "eos.t").exists():
        missing.append("VIA1_COMPOSE_DIR (CompOSE SFHo / HS(DD2) tables)")
    if not tdir or not Path(tdir).exists():
        missing.append("VIA1_TNTYST_DIR (CompOSE TNTYST table)")
    return missing


if __name__ == "__main__":
    import sys
    miss = _tables_available()
    if miss:
        print("rev5_table2: skipped, external tables not found: " + "; ".join(miss)
              + ". The stored results/eos_rev5_table2.json is left unchanged.")
        sys.exit(0)
    build()
