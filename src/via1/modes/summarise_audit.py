"""Summaries of the audit result files (reads results/modes_audit_*.csv, writes
results/modes_audit_summary.json with provenance).  Every number quoted in
paper/proofs/mode_bound_GR.tex for the audit comes from this file or from the CSVs it reads.
Usage: python -m via1.modes.summarise_audit
"""
from __future__ import annotations

import csv
import numpy as np

from via1.provenance import RESULTS, save_json


def read(name):
    p = RESULTS / name
    if not p.exists():
        return []
    rows = list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def realistic():
    out = {}
    for r in read("modes_audit_dissipative_realistic.csv"):
        key = f"{r['model']}|{r['target']}|{r['mode']}"
        o = out.setdefault(key, dict(M=r["M"], Mmax=r["Mmax"], fR_kHz=r["fR_kHz"], B_R=r["B_R"], B_rig=r["B_rig"],
                                     Fc_R=r["Fc_R"], Gstar_over_wR2=r["Gstar_over_wR2"], q_max=r["q_max"],
                                     Qinv_max=0, Qtilde_max=0, ratio_R_max=0, ratio_exact_max=0, ratio_rig_max=0,
                                     identity_err_max=0, residual_max=0, overlap_min=1, n_flagged=0, n=0))
        o["Qinv_max"] = max(o["Qinv_max"], r["Qinv"])
        o["Qtilde_max"] = max(o["Qtilde_max"], r["Qtilde_inv"])
        o["ratio_R_max"] = max(o["ratio_R_max"], r["ratio_R"])
        o["ratio_exact_max"] = max(o["ratio_exact_max"], r["ratio_exact"])
        o["ratio_rig_max"] = max(o["ratio_rig_max"], r["ratio_rig"])
        o["identity_err_max"] = max(o["identity_err_max"], r["identity_rel_err"])
        o["residual_max"] = max(o["residual_max"], r["residual"], r["residual_max_steps"])
        o["overlap_min"] = min(o["overlap_min"], r["overlap_min"])
        o["n_flagged"] += int(r["flags"] != "ok")
        o["n"] += 1
    return out


def fullgr():
    rows = read("modes_audit_fullgr_fmode.csv")
    keys = ["model", "target", "M", "R_km", "C", "f_GR_R", "tau_GR_R_s", "f_Cow_R", "w2_ratio_Cow_GR", "Fc_GR",
            "Fc_Cow", "Fc_ratio_Cow_GR", "B_GR", "R_E", "B_GR_eff", "B_Cow", "B_ratio_Cow_GR", "Lambda",
            "dev_Chan14", "dev_AK98", "tau_AK98_s", "max_mismatch_MR_core", "D_frac_mismatch_gt10pc", "res_R",
            "nodes_W"]
    tab = [{k: r.get(k) for k in keys} for r in rows]
    for r in rows + tab:
        # energy-normalised GR quantities (N_GR = K_fl/R_E): F_c^GR = R_E Fc_GR, ceiling R_E B_GR
        r["Fc_GR_N"] = r["R_E"] * r["Fc_GR"]
        r["Fc_ratio_Cow_GRN"] = r["Fc_Cow"] / r["Fc_GR_N"]
        r["B_ratio_Cow_GRN"] = r["B_Cow"] / (r["R_E"] * r["B_GR"])
        r["Qmin_GR_N"] = 1 / (r["R_E"] * r["B_GR"])
        r["Qmin_Cow"] = 1 / r["B_Cow"]
    agg = {}
    if rows:
        a = lambda k, sel=lambda r: True: [r[k] for r in rows if sel(r) and isinstance(r.get(k), float)]
        hi = lambda r: r["M"] >= 1.59
        agg = dict(dev_Chan14_absmax=max(abs(x) for x in a("dev_Chan14")),
                   dev_AK98_range=[min(a("dev_AK98")), max(a("dev_AK98"))],
                   w2_ratio_range=[min(a("w2_ratio_Cow_GR")), max(a("w2_ratio_Cow_GR"))],
                   w2_ratio_range_M16=[min(a("w2_ratio_Cow_GR", hi)), max(a("w2_ratio_Cow_GR", hi))],
                   Fc_ratio_range=[min(a("Fc_ratio_Cow_GR")), max(a("Fc_ratio_Cow_GR"))],
                   Fc_ratio_range_M16=[min(a("Fc_ratio_Cow_GR", hi)), max(a("Fc_ratio_Cow_GR", hi))],
                   B_ratio_range=[min(a("B_ratio_Cow_GR")), max(a("B_ratio_Cow_GR"))],
                   R_E_range=[min(a("R_E")), max(a("R_E"))],
                   FcN_ratio_range=[min(a("Fc_ratio_Cow_GRN")), max(a("Fc_ratio_Cow_GRN"))],
                   FcN_ratio_range_M16=[min(a("Fc_ratio_Cow_GRN", hi)), max(a("Fc_ratio_Cow_GRN", hi))],
                   BN_ratio_range=[min(a("B_ratio_Cow_GRN")), max(a("B_ratio_Cow_GRN"))],
                   BN_ratio_range_M16=[min(a("B_ratio_Cow_GRN", hi)), max(a("B_ratio_Cow_GRN", hi))],
                   Fc_GR_N_range=[min(a("Fc_GR_N")), max(a("Fc_GR_N"))],
                   Fc_Cow_range=[min(a("Fc_Cow")), max(a("Fc_Cow"))],
                   Qmin_GR_N_min=min(a("Qmin_GR_N")), Qmin_Cow_min=min(a("Qmin_Cow")),
                   f_GR_range=[min(a("f_GR_R")), max(a("f_GR_R"))],
                   tau_GR_range=[min(a("tau_GR_R_s")), max(a("tau_GR_R_s"))],
                   Fc_GR_max=max(a("Fc_GR")), Qmin_GR_eff_min=1 / max(a("B_GR_eff")),
                   residual_max=max(a("res_R")))
    return tab, agg


def dissipative():
    rows = read("modes_audit_fullgr_dissipative.csv")
    out = {}
    for r in rows:
        o = out.setdefault(r["star"], dict(B_GR=r["B_GR"], R_E=r["R_E"], B_GR_eff=r["B_GR_eff"], Qinv_max=0,
                                           ratio_B_max=0, ratio_Beff_max=0, ratio_Bex_eff_max=0,
                                           identity_ratio=[], residual_max=0))
        o["Qinv_max"] = max(o["Qinv_max"], r["Qinv_visc"])
        o["ratio_B_max"] = max(o["ratio_B_max"], r["ratio_B"])
        o["ratio_Beff_max"] = max(o["ratio_Beff_max"], r["ratio_Beff"])
        o["ratio_Bex_eff_max"] = max(o["ratio_Bex_eff_max"], r["ratio_Bex_eff"])
        o["identity_ratio"].append(r["identity_ratio"] / r["R_E"])
        o["residual_max"] = max(o["residual_max"], r["residual"])
    for o in out.values():
        x = np.array(o.pop("identity_ratio"))
        o["identity_over_RE_range"] = [float(x.min()), float(x.max())]
    w = read("modes_audit_fullgr_weights.csv")
    wts = {}
    for r in w:
        wts.setdefault(r["star"], []).append(r["R_k"])
    wsum = {k: dict(R_k_min=min(v), R_k_max=max(v), spread=(max(v) - min(v)) / np.mean(v)) for k, v in wts.items()}
    return out, wsum


def boundary():
    rows = read("modes_audit_boundary_term.csv")
    if not rows:
        return {}
    base = [r for r in rows if r["P_surf_MeVfm3"] < 1e-11]
    o = dict(B_surface_absmax=max(max(abs(r["B_R_re"]), abs(r["B_R_im"])) for r in base),
             identity_resid_re_absmax=max(abs(r["resid_total_re"]) for r in base),
             identity_resid_im_absmax=max(abs(r["resid_total_im"]) for r in base),
             B_at_1e2Psurf_max=max(r["B_at_1e2Psurf"] for r in base),
             B_at_1e4Psurf_max=max(r["B_at_1e4Psurf"] for r in base),
             depth_1e2Psurf_m_max=max(r["rdepth_1e2Psurf_m"] for r in base))
    # cut sensitivity: frequency change between P_surf x1 and x1e4, x1e8 (real M_R rows)
    ch = {}
    for r in rows:
        if r["case"] != "real_MR":
            continue
        k = (r["model"], r["target"], r["mode"])
        ch.setdefault(k, {})[r["P_surf_MeVfm3"]] = r["f_kHz"]
    d4, d8 = [], []
    for v in ch.values():
        ps = sorted(v)
        if len(ps) == 3:
            d4.append(abs(v[ps[1]] / v[ps[0]] - 1))
            d8.append(abs(v[ps[2]] / v[ps[0]] - 1))
    o.update(f_change_cut_x1e4_max=max(d4) if d4 else None, f_change_cut_x1e8_max=max(d8) if d8 else None)
    return o


def sequences():
    rows = read("modes_audit_sequences.csv")
    tp = read("modes_audit_turning_point.csv")
    n_unst = sum(1 for r in rows if r["branch"] == "unstable")
    n_keep = sum(1 for r in rows if r["keep"] in ("True", True))
    bad_nodes = [(r["model"], r["nc_fm3"]) for r in rows if r["branch"] == "stable" and r["nodes0_R"] != 0]
    return dict(n_rows=len(rows), n_unstable=n_unst, n_keep=n_keep, stable_rows_F_not_nodeless=bad_nodes,
                turning=[{k: r[k] for k in ("model", "Mmax", "rel_dnc", "rel_dM")} for r in tp],
                max_rel_dnc=max(abs(r["rel_dnc"]) for r in tp) if tp else None)


def latex_table(tab):
    """Rows of the full-GR vs Cowling table for paper/proofs/mode_bound_GR.tex
    (written to results/modes_audit_fullgr_table.tex; pasted verbatim)."""
    names = {"SLy4_L106": r"SLy4$_{L=106}$"}
    lines = []
    for r in tab:
        lab = r["target"] if isinstance(r["target"], str) else f"{r['M']:.1f}"
        lines.append(
            "%s & %.2f & %.1f & %.3f & %.0f & %.3f & %.2f & %.1e & %.1f & %.2f & %.1e & %.0f \\\\" % (
                names.get(r["model"], r["model"]), r["M"], r["R_km"], r["f_GR_R"], 1e3 * r["tau_GR_R_s"],
                r["f_Cow_R"], r["w2_ratio_Cow_GR"], r["Fc_GR_N"], r["Fc_ratio_Cow_GRN"], r["R_E"],
                1 / (r["R_E"] * r["B_GR"]), 1 / r["B_Cow"]))
    lines = [l.replace("e-0", r"\times10^{-").replace("e+0", r"\times10^{") for l in lines]
    out = []
    for l in lines:   # close the braces opened above and wrap numbers in math mode
        parts = l.split(" & ")
        parts = [("$" + p + "}$") if r"\times10^{" in p else p for p in parts]
        out.append(" & ".join(parts))
    (RESULTS / "modes_audit_fullgr_table.tex").write_text(
        "% generated by src/via1/modes/summarise_audit.py from results/modes_audit_fullgr_fmode.csv\n" + "\n".join(out) + "\n")


def run():
    tab, agg = fullgr()
    if tab:
        latex_table(tab)
    dis, wsum = dissipative()
    data = dict(realistic_radial=realistic(), fullgr_table=tab, fullgr_aggregate=agg, fullgr_dissipative=dis,
                fullgr_weights=wsum, boundary=boundary(), sequences=sequences(),
                validation=read("modes_audit_fullgr_validation.csv"))
    save_json("modes_audit_summary.json", data, __file__)
    import json
    print(json.dumps(data, indent=1, default=float)[:20000])


if __name__ == "__main__":
    run()
