"""Table III (tab:fullgr) without the stress-test EoS SLy4_L106, plus the
CompOSE models SFHo_tab, DD2_tab in two crust treatments, to quantify the crust--core glue artifact:
  * "glued"   : survey table (Read SLy crust glued at the P crossing, n_glue = 0.045-0.051 fm^-3);
  * "unified" : the CompOSE model's own (inhomogeneous, NSE) matter down to n = 0.025 fm^-3, consistent
                bridge to the Read crust at 0.0125 fm^-3 (via1.modes.unified).
Per star: full-GR l=2 f-mode (Lindblom-Detweiler + Zerilli QNM), F_c, Q_min = 1/(R_E B), R_E from the
first-order response (run_fullgr_fmode.star_fmode), plus the share of the stellar mass and of the
compression/dissipation integrals in n < 0.025 fm^-3 and in 0.025 <= n < n_glue.
Relativistic Cowling on the same star is attempted; the lowest root with F_c < 1 is accepted (its node count
in xi^r is recorded); otherwise NaN and flagged.
The rows of SLy4, DD2, FSU2, NL3 (physical set) and SLy4_L106 (stress test) are copied unchanged from
results/modes_audit_fullgr_fmode.csv (run_fullgr_fmode.py) and labelled.
Outputs: results/fullgr_rev4_modes.csv, results/fullgr_rev4_modes_summary.json,
         paper-ready rows in results/fullgr_rev4_modes_table.tex
Usage: python -m via1.modes.run_rev4_fullgr_table [--quick]
"""
from __future__ import annotations

import csv
import sys

import numpy as np

from via1.modes.core import MSUN_KM, MEVFM3_TO_KM2, freq_kHz
from via1.modes.fast import Background, cowling_shoot, real_roots, cowling_integrals
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nc_for_mass
from via1.modes.run_fullgr_fmode import star_fmode, nodes
from via1.modes.unified import load_unified
from via1.provenance import save_csv, save_json, RESULTS

MASSES = [1.4, 1.6, 1.8, 2.0]
VARIANTS = [("SFHo_tab", "glued"), ("SFHo_tab", "unified"), ("DD2_tab", "glued"), ("DD2_tab", "unified")]
PHYS_OLD = ["SLy4", "DD2", "FSU2", "NL3"]
STRESS = ["SLy4_L106"]
N_JUNCTION = 0.025


def load(model, variant):
    return load_unified(model) if variant == "unified" else load_eos(model)


def shares(t, st, p, ef, I, n_glue):
    """Mass fraction and integral shares by density layer."""
    bg = p.bg
    nd = ef["nodes"]
    P_mev = bg.P[nd] / MEVFM3_TO_KM2
    n_r = np.interp(np.log(P_mev), np.log(t["P"]), t["n"])
    r = ef["r"]
    wE = I["wD"] * bg.MR[nd]
    wDd = I["wD"] * (bg.MU - bg.MR)[nd]
    rho_w = 4 * np.pi * r**2 * np.exp(bg.lam[nd] / 2) * (bg.eps[nd])
    out = {}
    for lab, sel in (("lt_junction", n_r < N_JUNCTION), ("junction_to_glue", (n_r >= N_JUNCTION) & (n_r < n_glue))):
        f = lambda w: float(np.trapezoid(np.where(sel, w, 0), r) / np.trapezoid(w, r))
        out[f"Ec_share_{lab}"] = f(wE)
        out[f"D_share_{lab}"] = f(wDd) if np.any(wDd > 0) else 0.0
        out[f"proper_mass_share_{lab}"] = f(rho_w)
    return out


def cowling_checked(st, wGR):
    bg = Background(st)
    R = st.R
    rc = real_roots(lambda w: cowling_shoot(bg, w, 2, "R"), np.linspace(0.3 / R, 1.2 / R, 120))
    for w in rc:
        c = cowling_integrals(bg, w, 2, "R")
        if c["Fc"] < 1:
            c["nodes_xr"] = nodes(c["xr"])
            return w, c, len(rc)
    return None, None, len(rc)


def run_variant(model, variant, masses):
    t, eos = load(model, variant)
    tg, _ = load_eos(model)
    n_glue = float(tg["glue_n"])
    nc_max, Mmax = find_mmax(t, eos)
    targets = [(f"{m:.1f}", m) for m in masses if m < 0.99 * Mmax] + [("0.99Mmax", 0.99 * Mmax)]
    rows = []
    for lab, Mt in targets:
        nc = nc_for_mass(t, eos, Mt, nc_max)
        st = star_nc(t, eos, nc, 2001)
        row, p, wR, ef = star_fmode(st, lab, cowling=False)
        I = p.mode_integrals(wR, ef, "R")
        row.update(shares(t, st, p, ef, I, n_glue))
        wc, c, nroots = cowling_checked(st, wR)
        row["cowling_roots_found"] = nroots
        if wc is not None:
            row.update(f_Cow_R=freq_kHz(wc), Fc_Cow=c["Fc"], B_Cow=c["Qinv_bound"],
                       w2_ratio_Cow_GR=(wc / wR.real) ** 2, Fc_ratio_Cow_GR=c["Fc"] / I["Fc"],
                       B_ratio_Cow_GR=c["Qinv_bound"] / I["B"] if I["B"] > 0 else np.nan, cowling_flag="ok",
                       nodes_xr_Cow=c["nodes_xr"])
        else:
            row.update(f_Cow_R=np.nan, Fc_Cow=np.nan, B_Cow=np.nan, w2_ratio_Cow_GR=np.nan,
                       Fc_ratio_Cow_GR=np.nan, B_ratio_Cow_GR=np.nan, cowling_flag="no root with Fc<1")
        row = dict(model=model, crust=variant, set="physical", target=lab, nc_fm3=nc, Mmax=Mmax, n_glue=n_glue,
                   **{k: (float(np.real(v)) if isinstance(v, (complex, np.complexfloating)) else v) for k, v in row.items()})
        row["Qmin_GR_eff"] = 1.0 / row["B_GR_eff"] if row.get("B_GR_eff", 0) > 0 else np.inf
        rows.append(row)
        print({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()
               if k in ("model", "crust", "target", "M", "R_km", "f_GR_R", "Fc_GR", "R_E", "Qmin_GR_eff",
                        "f_Cow_R", "Ec_share_lt_junction", "Ec_share_junction_to_glue", "dev_Chan14")}, flush=True)
    return rows


def old_rows():
    with open(RESULTS / "modes_audit_fullgr_fmode.csv") as fh:
        rs = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    out = []
    for r in rs:
        if r["model"] in PHYS_OLD + STRESS:
            r = dict(r)
            r["crust"] = "glued"
            r["set"] = "stress" if r["model"] in STRESS else "physical"
            r["source"] = "results/modes_audit_fullgr_fmode.csv"
            out.append(r)
    return out


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def sci(x):
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10**e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def table_rows(rows):
    lines = []
    name = {"SFHo_tab": "SFHo", "DD2_tab": "DD2"}
    for r in rows:
        if r["set"] != "physical":
            continue
        lab = r["model"] if r["crust"] == "glued" and r["model"] in PHYS_OLD else \
            name.get(r["model"], r["model"]) + ("$^{\\rm u}$" if r["crust"] == "unified" else "$^{\\rm g}$")
        g = lambda k: fnum(r.get(k))
        BE = g("B_GR_eff")
        Rs = g("R_E")
        QGR = 1 / BE
        cow = g("f_Cow_R")
        if np.isfinite(cow):
            QC = 1 / g("B_Cow")
            cows = f"{cow:.3f} & {g('w2_ratio_Cow_GR'):.2f} & "
            cfc = f"{g('Fc_ratio_Cow_GR') / Rs:.1f}"   # Cowling F_c over the R_E-normalised GR F_c
            qcs = f"{QC:.0f}"
        else:
            cows, cfc, qcs = "-- & -- & ", "--", "--"
        lines.append(f"{lab} & {g('M'):.2f} & {g('R_km'):.1f} & {g('f_GR_R'):.3f} & {1e3 * g('tau_GR_R_s'):.0f} & "
                     f"{cows}{sci(Rs * g('Fc_GR'))} & {cfc} & {Rs:.2f} & {sci(QGR)} & {qcs} \\\\")
    return lines


def main(quick=False):
    masses = [1.4] if quick else MASSES
    new = []
    for model, variant in VARIANTS:
        new += run_variant(model, variant, masses)
    rows = old_rows() + new
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    rows_out = [{k: r.get(k, "") for k in keys} for r in rows]
    params = dict(variants=VARIANTS, masses=masses, N=2001, n_junction=N_JUNCTION,
                  copied=dict(models=PHYS_OLD + STRESS, source="results/modes_audit_fullgr_fmode.csv"))
    tag = "_quick" if quick else ""
    save_csv(f"fullgr_rev4_modes{tag}.csv", rows_out, __file__, params)
    # summary: physical set, stress set, glue artifact
    phys = [r for r in rows if r["set"] == "physical"]
    Fc = lambda r: fnum(r["R_E"]) * fnum(r["Fc_GR"])
    Q = lambda r: 1 / fnum(r["B_GR_eff"])
    summ = dict(
        phys_Fc_max=max(Fc(r) for r in phys), phys_Fc_argmax=max(phys, key=Fc)["model"],
        phys_Qmin=min(Q(r) for r in phys), phys_Qmin_arg=[(r["model"], r["crust"], r["target"]) for r in phys
                                                          if Q(r) == min(Q(x) for x in phys)][0],
        stress_Fc_max=max(Fc(r) for r in rows if r["set"] == "stress"),
        stress_Qmin=min(Q(r) for r in rows if r["set"] == "stress"),
    )
    glue = []
    for model in ("SFHo_tab", "DD2_tab"):
        for tgt in sorted({r["target"] for r in new if r["model"] == model}):
            a = [r for r in new if r["model"] == model and r["target"] == tgt and r["crust"] == "glued"]
            b = [r for r in new if r["model"] == model and r["target"] == tgt and r["crust"] == "unified"]
            if a and b:
                a, b = a[0], b[0]
                glue.append(dict(model=model, target=tgt, M_g=a["M"], M_u=b["M"], R_g=a["R_km"], R_u=b["R_km"],
                                 f_rel=b["f_GR_R"] / a["f_GR_R"] - 1, Fc_rel=Fc(b) / Fc(a) - 1, Qmin_rel=Q(b) / Q(a) - 1,
                                 Ec_share_lt_junction_u=b["Ec_share_lt_junction"],
                                 Ec_share_junction_to_glue_u=b["Ec_share_junction_to_glue"],
                                 D_share_junction_to_glue_u=b["D_share_junction_to_glue"]))
    summ["glue_vs_unified"] = glue
    if glue:
        summ["glue_max_abs_rel"] = dict(f=max(abs(g["f_rel"]) for g in glue), Fc=max(abs(g["Fc_rel"]) for g in glue),
                                        Qmin=max(abs(g["Qmin_rel"]) for g in glue))
    dd = [r for r in rows if r["model"] in ("DD2", "DD2_tab") and r["target"] in ("1.4", "0.99Mmax")]
    summ["DD2_rmf_vs_tab"] = [dict(model=r["model"], crust=r["crust"], target=r["target"], Fc=Fc(r), Qmin=Q(r),
                                   f=fnum(r["f_GR_R"])) for r in dd]
    save_json(f"fullgr_rev4_modes_summary{tag}.json", summ, __file__, params)
    (RESULTS / f"fullgr_rev4_modes_table{tag}.tex").write_text(
        "% generated by src/via1/modes/run_rev4_fullgr_table.py\n" + "\n".join(table_rows(rows)) + "\n")
    print(summ)
    return rows, summ


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
