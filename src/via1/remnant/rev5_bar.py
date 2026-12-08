"""background dependence of the m=2 bar estimate, and audit of the
numbers quoted from results/remnant_audit_bar.csv and results/remnant_rev4_modes_bar_GR.csv.

Part "audit" (no recomputation): per EoS set (physical / stress SLy4_L106) and Delta M profile, the minimum and
median of L_GW/Edot_max (Cowling and full GR), the GR/Cowling factors of L_GW/Edot and of tau_visc (inertial and
fluid frame), the star that sets each minimum, and the minimum damping times.

Part "backgrounds" (new): the same calculation (bar_compression.damping, bar_fullgr.fmode_gr) on backgrounds not
in the rev3/rev4 runs:
  * cold, 0.99 M_max (most compact stable star of each analytic physical EoS: SLy4, DD2, FSU2, NL3);
  * cold CompOSE tables SFHo, HS(DD2) (npe, glued crust) at 1.8 Msun, 0.97 and 0.99 M_max;
  * hot, isentropic, neutrino-transparent beta-equilibrium stars, s = 1 and 2 k_B/baryon (cached tables
    results/eos_tab_hot_*), for SLy4, DD2, FSU2, NL3 (npe mu), SFHo, HS(DD2) (npe), at 1.8 Msun, 0.97 and
    0.99 M_max of the hot sequence (until rev6 only SLy4, SFHo, HS(DD2) at 1.8 Msun and
    0.97 M_max, which left out the stiff-L EoSs that set the cold minimum).
    Delta M there is the table's own isentropic Delta M (profile "own"); the "envelope" stress profile is as in
    bar_compression (Delta M = 0.184 M_R wherever n < n_sat).
The rotation-law grid, Omega_max, Omega_p and formulas are those of bar_compression.
Outputs: results/remnant_rev5_bar_backgrounds.csv, results/remnant_rev5_bar_summary.json
Usage: python -m via1.remnant.rev5_bar [audit|backgrounds|all] [--quick]
"""
from __future__ import annotations

import csv
import itertools
import sys

import numpy as np

from via1.eos.tables import cold_table, hot_table, tov_sequence, TABULATED
from via1.modes.core import TabulatedEoS, MEVFM3_TO_KM2, MSUN_KM
from via1.modes.fast import make_star
from via1.provenance import save_csv, save_json, RESULTS
from via1.remnant.bar_compression import (LAWS, OMAX_KHZ, OP_OVER_OMAX, NSAT, fmode, omega_law, damping, dM_profiles)
from via1.remnant.bar_fullgr import fmode_gr

C_KM_S = 2.99792458e5
HOT_MODELS = ("SLy4", "DD2", "FSU2", "NL3", "SFHo_tab", "DD2_tab")


def _load(f):
    return list(csv.DictReader(l for l in open(RESULTS / f) if not l.startswith("#")))


def audit():
    out = {}
    g = _load("remnant_rev4_modes_bar_GR.csv")
    for st in ("physical", "stress"):
        for prof in ("cold", "hot", "envelope"):
            rs = [r for r in g if r["set"] == st and r["dM_profile"] == prof and r["amplitude"] == "Lagrangian"]
            G = np.array([float(r["LGW_over_Edot_GR"]) for r in rs])
            C = np.array([float(r["LGW_over_Edot_Cow"]) for r in rs])
            ti = np.array([float(r["tau_in_ms_GR"]) / float(r["tau_in_ms_Cow"]) for r in rs])
            ts = np.array([float(r["tau_sig_ms_GR"]) / float(r["tau_sig_ms_Cow"]) for r in rs])
            ag, ac = rs[int(G.argmin())], rs[int(C.argmin())]
            out[f"GR|{st}|{prof}"] = dict(
                LGW_over_Edot_GR_min=float(G.min()), LGW_over_Edot_GR_median=float(np.median(G)),
                argmin_GR=(ag["model"], float(ag["M"])),
                LGW_over_Edot_Cow_min=float(C.min()), LGW_over_Edot_Cow_median=float(np.median(C)),
                argmin_Cow=(ac["model"], float(ac["M"])),
                factor_LGW_over_Edot=[float((G / C).min()), float((G / C).max())],
                factor_tau_in=[float(ti.min()), float(ti.max())], factor_tau_sig=[float(ts.min()), float(ts.max())])
    b = _load("remnant_audit_bar.csv")
    for st, sel in (("physical", lambda m: m != "SLy4_L106"), ("stress", lambda m: m == "SLy4_L106")):
        for prof in ("cold", "hot", "envelope"):
            rs = [r for r in b if sel(r["model"]) and r["dM_profile"] == prof and r["amplitude"] == "Lagrangian"]
            ti = min(rs, key=lambda r: float(r["tau_in_ms"]))
            ts = min(rs, key=lambda r: float(r["tau_sig_ms"]))
            L = min(rs, key=lambda r: float(r["LGW_over_Edot"]))
            out[f"Cow|{st}|{prof}"] = dict(
                tau_in_ms_min=float(ti["tau_in_ms"]), tau_in_argmin=(ti["model"], float(ti["M"])),
                tau_sig_ms_min=float(ts["tau_sig_ms"]), tau_sig_argmin=(ts["model"], float(ts["M"])),
                tau_sig_ms_median=float(np.median([float(r["tau_sig_ms"]) for r in rs])),
                tau_in_ms_median=float(np.median([float(r["tau_in_ms"]) for r in rs])),
                LGW_over_Edot_min=float(L["LGW_over_Edot"]), LGW_argmin=(L["model"], float(L["M"])),
                LGW_over_Edot_median=float(np.median([float(r["LGW_over_Edot"]) for r in rs])))
    stars = sorted({(r["model"], round(float(r["M"]), 3)) for r in g})
    out["stars_rev4"] = stars
    return out


def star_from_table(t, M_target):
    ok = (t["M_R"] > 0) & np.isfinite(t["M_R"])
    eos = TabulatedEoS.from_MeVfm3(t["P"][ok], t["eps"][ok], t["M_U"][ok], t["M_R"][ok], name=t["model"],
                                   P_surf=t["P"][ok][0] * 1.0001)
    seq = tov_sequence(t, npc=40)
    if isinstance(M_target, str):
        M_target = float(M_target.replace("Mmax", "")) * seq["Mmax"]
    i = int(np.argmax(seq["M"]))
    Pc = float(np.interp(M_target, seq["M"][: i + 1], seq["Pc"][: i + 1]))
    st = make_star(eos, Pc * MEVFM3_TO_KM2, npts=2001, P_stop_rel=None)
    return st, seq["Mmax"]


def backgrounds(quick=False):
    cases = []
    if quick:
        cases = [("SLy4", "cold", "0.99Mmax")]
    else:
        for m in ("SLy4", "DD2", "FSU2", "NL3"):
            cases.append((m, "cold", "0.99Mmax"))
        for m in ("SFHo_tab", "DD2_tab"):
            for Mt in (1.8, "0.97Mmax", "0.99Mmax"):
                cases.append((m, "cold", Mt))
        # hot backgrounds for every physical EoS family, including the stiff-L ones (FSU2, NL3)
        # that set the cold minimum, and the most compact hot star (0.99 M_max of the hot sequence)
        for m in HOT_MODELS:
            for s in (1, 2):
                for Mt in (1.8, "0.97Mmax", "0.99Mmax"):
                    cases.append((m, f"hot_s{s}", Mt))
    rows, stars = [], []
    for model, bgk, Mt in cases:
        if bgk == "cold":
            t = cold_table(model)
        else:
            t = hot_table(model, s=float(bgk.split("s")[1]), muons=model not in TABULATED)
        try:
            st, Mmax = star_from_table(t, Mt)
            fc = fmode(st)
            fg = fmode_gr(st)
        except Exception as e:            # recorded, not hidden
            stars.append(dict(model=model, background=bgk, target=str(Mt), error=repr(e)))
            print("FAILED", model, bgk, Mt, repr(e), flush=True)
            continue
        s = dict(model=model, background=bgk, target=str(Mt), M=st.M / MSUN_KM, R_km=st.R,
                 compactness=st.M / st.R, Mmax=Mmax, f_Cow_kHz=fc["f_kHz"], f_GR_kHz=fg["f_kHz"],
                 im_frac_theta_GR=fg["im_frac"])
        stars.append(s)
        print(s, flush=True)
        dMs_c, n_r = dM_profiles(t, fc)
        dMs_g, _ = dM_profiles(t, fg)
        prof = {"own": "cold", "envelope": "envelope"}
        for (law, q, rc, rmax), omk, opr in itertools.product(LAWS, OMAX_KHZ, OP_OVER_OMAX):
            Om = 2 * np.pi * omk * 1e3 / C_KM_S
            Op = opr * Om
            sig = lambda v: 2 * np.abs(Om * omega_law(v, q, rc, rmax) - Op)
            for lab, key in prof.items():
                dc = damping(fc, sig, Op, dMs_c[key], "lag")
                dg = damping(fg, sig, Op, dMs_g[key], "lag")
                rows.append(dict(s, law=law, Omax_kHz=omk, Op_over_Omax=opr, f2_kHz=2 * opr * omk, dM_profile=lab,
                                 LGW_over_Edot_Cow=dc["LGW_over_Edot"], LGW_over_Edot_GR=dg["LGW_over_Edot"],
                                 tau_in_ms_Cow=dc["tau_in_ms"], tau_in_ms_GR=dg["tau_in_ms"],
                                 tau_sig_ms_Cow=dc["tau_sig_ms"], tau_sig_ms_GR=dg["tau_sig_ms"]))
    params = dict(cases=[list(map(str, c)) for c in cases], laws=LAWS, Omax_kHz=OMAX_KHZ, Op_over_Omax=OP_OVER_OMAX,
                  amplitude="Lagrangian", modulus="U (frozen)")
    tag = "_quick" if quick else ""
    save_csv(f"remnant_rev5_bar_backgrounds{tag}.csv", rows, __file__, params)
    summ = dict(stars=stars)
    for bgk in sorted({r["background"] for r in rows}):
        for lab in ("own", "envelope"):
            rs = [r for r in rows if r["background"] == bgk and r["dM_profile"] == lab]
            if not rs:
                continue
            G = np.array([r["LGW_over_Edot_GR"] for r in rs]); C = np.array([r["LGW_over_Edot_Cow"] for r in rs])
            summ[f"{bgk}|{lab}"] = dict(
                LGW_over_Edot_GR_min=float(G.min()), LGW_over_Edot_GR_median=float(np.median(G)),
                argmin_GR=(rs[int(G.argmin())]["model"], rs[int(G.argmin())]["M"]),
                LGW_over_Edot_Cow_min=float(C.min()), LGW_over_Edot_Cow_median=float(np.median(C)),
                argmin_Cow=(rs[int(C.argmin())]["model"], rs[int(C.argmin())]["M"]),
                tau_in_ms_Cow_min=float(min(r["tau_in_ms_Cow"] for r in rs)),
                tau_sig_ms_Cow_min=float(min(r["tau_sig_ms_Cow"] for r in rs)),
                tau_in_ms_GR_min=float(min(r["tau_in_ms_GR"] for r in rs)),
                tau_sig_ms_GR_min=float(min(r["tau_sig_ms_GR"] for r in rs)))
            for model in sorted({r["model"] for r in rs}):     # per-EoS minima
                rm = [r for r in rs if r["model"] == model]
                Gm = np.array([r["LGW_over_Edot_GR"] for r in rm])
                Cm = np.array([r["LGW_over_Edot_Cow"] for r in rm])
                summ[f"{bgk}|{lab}|{model}"] = dict(
                    LGW_over_Edot_GR_min=float(Gm.min()), argmin_GR_M=rm[int(Gm.argmin())]["M"],
                    LGW_over_Edot_Cow_min=float(Cm.min()),
                    tau_in_ms_GR_min=float(min(r["tau_in_ms_GR"] for r in rm)),
                    tau_sig_ms_GR_min=float(min(r["tau_sig_ms_GR"] for r in rm)))
    all_rows = [r for r in rows]
    for lab in ("own", "envelope"):                         # global minimum over every background (rev7)
        rs = [r for r in all_rows if r["dM_profile"] == lab]
        if rs:
            G = np.array([r["LGW_over_Edot_GR"] for r in rs])
            a = rs[int(G.argmin())]
            summ[f"ALL|{lab}"] = dict(LGW_over_Edot_GR_min=float(G.min()),
                                      argmin=(a["model"], a["background"], a["M"]))
    return rows, summ, params


def main(what="all", quick=False):
    summ = {}
    params = {}
    if what in ("audit", "all"):
        summ["audit"] = audit()
    if what in ("backgrounds", "all"):
        _, sb, params = backgrounds(quick)
        summ["backgrounds"] = sb
    tag = "_quick" if quick else ""
    save_json(f"remnant_rev5_bar_summary{tag}.json", summ, __file__, dict(what=what, **params))
    return summ


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "all", quick="--quick" in sys.argv)
