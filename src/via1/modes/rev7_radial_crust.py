"""radial F mode with a sub-saturation Delta M below the crust-core glue point.

    PYTHONPATH=src python -m via1.modes.rev7_radial_crust

WHY. The mode tables (eos.tables.cold_table) glue the Read et al. SLy crust below n_t ~ 0.08 fm^-3 with
Delta M = 0 there (crust.py).  Sec. IV finds Delta M/M_R <~ 0.10 in 0.02-0.16 fm^-3 in the CompOSE tables with
nuclei (results/eos_rev5_subsat_summary.json: 0.1003 over all points, 0.0924 over reliable ones), and the radial
F mode has a large compressional amplitude in the outer layers.  The conclusion "the radial bounce can be damped
appreciably only for stiff symmetry energy or near collapse" (Secs. V, IX) used Delta M = 0 in the crust.

METHOD. For every star kept in results/modes_audit_sequences.csv (stable branch, F identified with 0 nodes, omega^2>0)
the star and the F eigenfunction are recomputed exactly as there (run_audit_sequences.row_for: cold_table, N = 2001,
equilibrium modulus M_R, frequency sqrt(sigma0_R)/R).  With the weights of fast.radial_integrals
    K = int e^{(3lam-nu)/2}(eps+P) xi_r^2 r^2 dr,   D = int e^{(lam+nu)/2} dM theta^2 r^2 dr,   Q^-1 <= D/(2 w^2 K),
the crust contribution D_sub = int_layer e^{(lam+nu)/2} f M_R theta^2 r^2 dr is ADDED with
    f = 0.0924 (largest reliable sub-saturation value), 0.1003 (largest value, all points), 0.184 (envelope stress
    profile of the bar model, Delta M = 0.184 M_R below n_sat; here applied below the glue point only),
on two layers: (A) 0.02 fm^-3 <= n < n_glue (range covered by the tables), (B) the whole crust n < n_glue.
The eigenfunction is kept (first order in Delta M: the bound's integrals are evaluated on the real-modulus
eigenfunction, as for the core).  Also reported: the share of the compressional integral E = int w_D M theta^2
in n < n_glue and in n < n_sat = 0.16 fm^-3.  n(r) is from the table (ln P -> ln n).
Outputs: results/modes_rev7_radial_crust.csv, results/modes_rev7_radial_crust_summary.json
"""
from __future__ import annotations

import csv
import numpy as np

from via1.modes.core import MSUN_KM
from via1.modes.fast import Background, radial_shoot
from via1.modes.run_dissipative_realistic import load_eos, star_nc
from via1.provenance import save_csv, save_json, RESULTS

F_VALUES = {"reliable_0.0924": 0.0924, "all_0.1003": 0.1003, "envelope_0.184": 0.184}
N_LO_TABLES = 0.02
NSAT = 0.16
PHYSICAL = ["SLy4", "IUFSU", "DD2", "FSU2", "NL3", "SFHo_tab", "DD2_tab"]
STRESS = ["SLy4_L76", "SLy4_L106"]


def _kept():
    rows = [r for r in csv.DictReader(l for l in open(RESULTS / "modes_audit_sequences.csv") if not l.startswith("#"))]
    return [r for r in rows if r["keep"] == "True"]


def star_row(name, t, eos, nc, sigma0_R):
    st = star_nc(t, eos, nc, 2001)
    bg = Background(st)
    R = st.R
    w = np.sqrt(sigma0_R) / R
    _, rr, ys, M = radial_shoot(bg, np.array([w]), "R", return_sol=True)
    sl = slice(None, None, 2)
    xi, DP = np.real(ys[:, 0, 0]), np.real(ys[:, 1, 0])
    Mr = np.real(M[:, 0])
    th = -DP / Mr
    lam, nu, h, MU, MR, P = bg.lam[sl], bg.nu[sl], bg.h[sl], bg.MU[sl], bg.MR[sl], bg.P[sl]
    # n(r) from the table: P [km^-2] -> MeV fm^-3 via the eos object's own conversion (TabulatedEoS stores both)
    Pt = np.asarray(t["P"], float); nt = np.asarray(t["n"], float)
    from via1.modes.core import MEVFM3_TO_KM2
    Pm = np.maximum(P / MEVFM3_TO_KM2, Pt[0])
    n = np.exp(np.interp(np.log(Pm), np.log(Pt), np.log(nt)))
    n_glue = float(t["glue_n"]) if "glue_n" in t else float(nt[np.argmax(np.asarray(t["region"]) == 1)])
    K = np.trapezoid(np.exp((3 * lam - nu) / 2) * h * (rr * xi) ** 2 * rr**2, rr)
    wD = np.exp((lam + nu) / 2) * th**2 * rr**2
    w2 = w**2
    D_core = np.trapezoid(wD * (MU - MR), rr)
    E = np.trapezoid(wD * Mr, rr)
    crust = n < n_glue
    layerA = crust & (n >= N_LO_TABLES)
    out = dict(model=name, nc_fm3=nc, M=st.M / MSUN_KM, R_km=R, n_glue=n_glue,
               Qmin_core=2 * w2 * K / D_core if D_core > 0 else np.inf,
               Fc=E / (w2 * K),
               E_share_crust=float(np.trapezoid(wD * Mr * crust, rr) / E),
               E_share_below_nsat=float(np.trapezoid(wD * Mr * (n < NSAT), rr) / E),
               D_core_check=float(np.trapezoid(wD * (MU - MR) * crust, rr) / D_core) if D_core > 0 else np.nan)
    for lab, f in F_VALUES.items():
        for lay, mask in (("A", layerA), ("B", crust)):
            D_sub = np.trapezoid(wD * f * MR * mask, rr)
            out[f"Qmin_{lay}_{lab}"] = 2 * w2 * K / (D_core + D_sub)
            out[f"Dsub_over_Dcore_{lay}_{lab}"] = D_sub / D_core if D_core > 0 else np.inf
    return out


def main():
    rows = []
    cache = {}
    for r in _kept():
        name = r["model"]
        if name not in cache:
            cache[name] = load_eos(name)
        t, eos = cache[name]
        o = star_row(name, t, eos, float(r["nc_fm3"]), float(r["sigma0_R"]))
        o["Qmin_core_sequences_csv"] = 1.0 / float(r["BF_R"])
        rows.append(o)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()
               if k in ("model", "M", "Qmin_core", "Qmin_core_sequences_csv", "Qmin_A_all_0.1003",
                        "Qmin_B_envelope_0.184", "E_share_crust")}, flush=True)
    save_csv("modes_rev7_radial_crust.csv", rows, __file__, dict(F_VALUES=F_VALUES, N_LO_TABLES=N_LO_TABLES, NSAT=NSAT))
    S = {}
    for setname, models, mmin in (("physical", PHYSICAL, 0.0), ("stress", STRESS, 0.0),
                                  ("physical_M>=1.2", PHYSICAL, 1.2), ("stress_M>=1.2", STRESS, 1.2)):
        rs = [x for x in rows if x["model"] in models and x["M"] >= mmin]
        keys = ["Qmin_core"] + [f"Qmin_{l}_{f}" for f in F_VALUES for l in ("A", "B")]
        S[setname] = {k: dict(min=float(min(x[k] for x in rs)),
                              argmin=[(x["model"], round(x["M"], 4)) for x in rs if x[k] == min(y[k] for y in rs)][0])
                      for k in keys}
        S[setname]["E_share_crust_max"] = float(max(x["E_share_crust"] for x in rs))
        S[setname]["E_share_below_nsat_max"] = float(max(x["E_share_below_nsat"] for x in rs))
        S[setname]["max_rel_Qcore_vs_sequences"] = float(max(abs(x["Qmin_core"] / x["Qmin_core_sequences_csv"] - 1)
                                                            for x in rs))
        for m in models:
            rm = [x for x in rs if x["model"] == m]
            if rm:
                S[f"{setname}|{m}"] = {k: float(min(x[k] for x in rm)) for k in keys}
                S[f"{setname}|{m}"]["ratio_core_over_A0.1003_max"] = float(
                    max(x["Qmin_core"] / x["Qmin_A_all_0.1003"] for x in rm))
    save_json("modes_rev7_radial_crust_summary.json", S, __file__, dict(F_VALUES=F_VALUES))
    return rows, S


if __name__ == "__main__":
    main()
