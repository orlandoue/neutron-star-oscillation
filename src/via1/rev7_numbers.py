"""Key numerical results, regenerated from the stored results with the rounding direction made
explicit (lower bounds DOWN, upper bounds UP).

    PYTHONPATH=src python -m via1.rev7_numbers

Inputs: only files in results/ (no external tables needed).  Output: results/rev7_numbers.json, with one entry per
quoted figure: value (unrounded), the rounded text, the rounding direction and the source file(s).
"""
from __future__ import annotations
import csv
import json
import math
from collections import defaultdict
import numpy as np
from .provenance import RESULTS, save_json


# ----------------------------------------------------------------------------------------------- rounding helpers
def _dec(x, sig):
    return sig - 1 - int(math.floor(math.log10(abs(x))))


def round_dir(x, sig, direction):
    """Round x to `sig` significant figures, DOWN (floor) or UP (ceil); returns a float."""
    if x == 0 or not math.isfinite(x):
        return x
    d = _dec(x, sig)
    f = 10.0 ** d
    v = math.floor(x * f) / f if direction == "down" else math.ceil(x * f) / f
    return round(v, max(d, 0) + 2)


def fmt(v, sig):
    """Plain text with `sig` significant figures (no exponent below 1e4)."""
    if v == 0:
        return "0"
    d = _dec(v, sig)
    if d <= 0:
        return f"{v:.0f}"
    return f"{v:.{d}f}"


def lower(x, sig=2, integer_above_10=False):
    if integer_above_10 and x >= 10:
        return dict(value=x, rounded=float(math.floor(x)), text=f"{math.floor(x):d}", direction="down (lower bound)")
    v = round_dir(x, sig, "down")
    return dict(value=x, rounded=v, text=fmt(v, sig), direction="down (lower bound)")


def upper(x, sig=2):
    v = round_dir(x, sig, "up")
    return dict(value=x, rounded=v, text=fmt(v, sig), direction="up (upper bound)")


def nearest(x, sig=2, integer_above_10=False):
    if integer_above_10 and x >= 10:
        return dict(value=x, rounded=float(round(x)), text=f"{round(x):d}", direction="nearest (central value)")
    v = float(f"{x:.{sig}g}")
    return dict(value=x, rounded=v, text=fmt(v, sig), direction="nearest (central value)")


def _json(name):
    d = json.loads((RESULTS / name).read_text(encoding="utf-8"))
    return d.get("data", d)


def _csv(name):
    with open(RESULTS / name, encoding="utf-8") as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


# ----------------------------------------------------------------------------------------------- items
def r52_roundings():
    """Bounds quoted in the paper, rounded in the conservative direction."""
    fg = _json("fullgr_rev4_modes_summary.json")
    st = _json("rev3_separate_stress.json")
    bar = _json("remnant_rev4_modes_bar_GR_summary.json")
    out = dict(
        stress_Fc_fullgr=dict(upper(fg["stress_Fc_max"], 3), src="fullgr_rev4_modes_summary.json:stress_Fc_max"),
        stress_Qmin_fullgr=dict(lower(fg["stress_Qmin"], 2), src="fullgr_rev4_modes_summary.json:stress_Qmin"),
        phys_Fc_fullgr=dict(upper(fg["phys_Fc_max"], 2), src="fullgr_rev4_modes_summary.json:phys_Fc_max"),
        phys_Qmin_fullgr=dict(lower(fg["phys_Qmin"], 2), src="fullgr_rev4_modes_summary.json:phys_Qmin"),
        bar_core_Cow_min=dict(lower(bar["Lagrangian,core|hot|physical"]["LGW_over_Edot_Cow_min"], 2),
                              src="remnant_rev4_modes_bar_GR_summary.json:'Lagrangian,core|hot|physical'"),
        bar_core_GR_min=dict(lower(bar["Lagrangian,core|hot|physical"]["LGW_over_Edot_GR_min"], 2),
                             src="remnant_rev4_modes_bar_GR_summary.json:'Lagrangian,core|hot|physical'"),
        bar_tau_Cow_s=dict(lower(min(bar[k]["tau_in_ms_Cow_min"] for k in
                                     ("Lagrangian|cold|physical", "Lagrangian|hot|physical")) / 1e3, 2),
                           src="remnant_rev4_modes_bar_GR_summary.json:tau_in_ms_Cow_min (physical)"),
        bar_tau_GR_s=dict(lower(min(bar[k]["tau_in_ms_GR_min"] for k in
                                    ("Lagrangian|cold|physical", "Lagrangian|hot|physical")) / 1e3, 2),
                          src="remnant_rev4_modes_bar_GR_summary.json:tau_in_ms_GR_min (physical)"),
        bar_tau_stress_env_Cow_ms=dict(lower(bar["Lagrangian|envelope|stress"]["tau_in_ms_Cow_min"], 2),
                                       src="remnant_rev4_modes_bar_GR_summary.json:'Lagrangian|envelope|stress'"),
    )
    out["phys_dMMR_cold"] = dict(upper(st["max_dMMR_cold_npemu"]["phys"][0], 3),
                                 src="rev3_separate_stress.json:max_dMMR_cold_npemu.phys")
    # the stress-test maxima are quoted as the values reached ("reaches 0.184"), not as bounds: nearest
    out["stress_dMMR_cold"] = dict(nearest(st["max_dMMR_cold_npemu"]["stress"][0], 3),
                                   src="rev3_separate_stress.json:max_dMMR_cold_npemu.stress")
    out["phys_dMMR_shift"] = dict(upper(st["dMMRshift_max_n1_T<=10"]["phys"][0], 3),
                                  src="rev3_separate_stress.json:dMMRshift_max_n1_T<=10.phys")
    out["phys_dMMR_trapped"] = dict(upper(st["max_dMMR_trapped"]["phys"][0], 2),
                                    src="rev3_separate_stress.json:max_dMMR_trapped.phys")
    out["stress_dMMR_trapped"] = dict(nearest(st["max_dMMR_trapped"]["stress"][0], 2),
                                      src="rev3_separate_stress.json:max_dMMR_trapped.stress")
    for n in (2, 3):
        for T in (5, 10):
            for st_ in ("phys", "stress"):
                v = st[f"Qshift_min_n{n}_T<={T}"][st_][0]
                out[f"Qloc_{st_}_n{n}_T{T}"] = dict(lower(v, 2), src=f"rev3_separate_stress.json:Qshift_min_n{n}_T<={T}")
    return out


def tau_visc():
    """tau_visc >= Q_min/(pi f) for f2 = 2.5-3.5 kHz, by script.  The full-GR Q_min holds in the
    window 1.4 Msun <= M <= 0.99 Mmax.  The Cowling values (results/gw_consequences.csv, column Qf_R) are given both in
    that window and over the whole survey (1.2 Msun <= M), where the minimum is lower."""
    fg = _json("fullgr_rev4_modes_summary.json")
    f_lo, f_hi = 2.5e3, 3.5e3
    res = {}
    for k, q in (("phys", fg["phys_Qmin"]), ("stress", fg["stress_Qmin"])):
        res[k] = dict(Qmin=q, tau_s_at_3p5kHz=lower(q / (math.pi * f_hi), 2),
                      tau_s_at_2p5kHz=lower(q / (math.pi * f_lo), 2))
    # Cowling f-mode survey value in the same window and on the same stars (full-GR table, column B_Cow)
    rows = _csv("fullgr_rev4_modes.csv")
    q, m, t = min((1 / float(x["B_Cow"]), x["model"], x["target"]) for x in rows if x["set"] == "physical")
    res["cowling_window"] = dict(Qmin=lower(q, 2), model=m, target=t,
                                 tau_ms_at_3p5kHz=lower(1e3 * q / (math.pi * f_hi), 2),
                                 tau_ms_at_2p5kHz=lower(1e3 * q / (math.pi * f_lo), 2))
    # the whole Cowling survey (1.2 Msun <= M, results/gw_consequences.csv) reaches lower values below 1.4 Msun
    g = _csv("gw_consequences.csv")
    phys = {"SLy4", "DD2", "NL3", "FSU2", "SFHo_tab", "DD2_tab"}
    q2, m2, M2 = min((float(x["Qf_R"]), x["model"], float(x["M"])) for x in g
                     if x["model"] in phys and x["near_Mmax"] != "True")
    res["cowling_all_masses"] = dict(Qmin=lower(q2, 2), model=m2, M=M2)
    res["src"] = "fullgr_rev4_modes_summary.json; fullgr_rev4_modes.csv (B_Cow); gw_consequences.csv (Qf_R)"
    return res


def chan_count():
    """number of stars in the M omega(Lambda) check and the max deviation."""
    r = _csv("fullgr_rev4_modes.csv")
    cnt = defaultdict(int)
    for x in r:
        cnt[f"{x['set']}|{x['crust']}"] += 1
    dev = max(abs(float(x["dev_Chan14"])) for x in r)
    return dict(n_stars=len(r), by_set=dict(cnt), max_abs_dev=upper(dev * 100, 2), src="fullgr_rev4_modes.csv")


def radial_ratios():
    """ratio eigenfunction-free bound / survey estimate, (a) along the survey sequences of Fig. 4
    (1.2 Msun <= M <= 0.97 Mmax, stable branch), (b) in the 18 realistic radial modes of the dissipative test."""
    r = _csv("modes_eos_sequences.csv")
    models = sorted({x["model"] for x in r})
    seq = {}
    allq, allq_phys = [], []
    for m in models:
        s = sorted([x for x in r if x["model"] == m], key=lambda x: float(x["nc_fm3"]))
        M = np.array([float(x["M"]) for x in s]); i = int(M.argmax()); Mmax = M[i]
        sel = [x for x, mm in zip(s[:i + 1], M[:i + 1]) if 1.2 <= mm <= 0.97 * Mmax]
        q = [float(x["Brig"]) / float(x["BF_R"]) for x in sel]
        Qs = [1 / float(x["BF_R"]) for x in sel]; Qf = [1 / float(x["Brig"]) for x in sel]
        seq[m] = dict(n=len(sel), ratio=[min(q), max(q)], Q_survey=[min(Qs), max(Qs)], Q_free=[min(Qf), max(Qf)])
        allq += q
        if m not in ("SLy4_L76", "SLy4_L106", "IUFSU"):
            allq_phys += q
    a = _json("modes_audit_summary.json")["realistic_radial"]
    rr = [v["B_rig"] / v["B_R"] for v in a.values()]
    return dict(survey=dict(per_model=seq, ratio_all=[lower(min(allq), 2), upper(max(allq), 2)],
                            ratio_physical=[lower(min(allq_phys), 2), upper(max(allq_phys), 2)],
                            window="1.2 Msun <= M <= 0.97 Mmax, stable branch", src="modes_eos_sequences.csv"),
                realistic_test=dict(n=len(rr), ratio=[lower(min(rr), 2), upper(max(rr), 2)],
                                    src="modes_audit_summary.json:realistic_radial (B_rig/B_R)"))


def channel_sum():
    """per-channel sum over total Delta M, npe mu (cold and transparent), the nine physically consistent analytic
    EoSs, n = n0, 2n0, 3n0 (results/eos_map_<EoS>.csv, columns dM_ch0 + dM_ch1 over dM)."""
    names = ["SLy4", "DD2", "NL3", "NL3wr_0.03", "NL3wr_0.06", "FSU2", "FSU2wr_0.02", "FSU2wr_0.04", "FSU2wr_0.06"]
    vals = []
    for nm in names:
        for x in _csv(f"eos_map_{nm}.csv"):
            if x["regime"] not in ("cold_npemu", "transparent_npemu"):
                continue
            if not any(abs(float(x["n_n0"]) - k) < 1e-6 for k in (1, 2, 3)):
                continue
            dm, c0, c1 = float(x["dM"]), float(x["dM_ch0"]), float(x["dM_ch1"])
            if dm > 0:
                vals.append((c0 + c1) / dm)
    return dict(n=len(vals), ratio=[lower(min(vals), 3), upper(max(vals), 3)],
                overestimate_percent=[lower(100 * (min(vals) - 1), 1), upper(100 * (max(vals) - 1), 2)],
                src="eos_map_<EoS>.csv (cold_npemu, transparent_npemu; n/n0 = 1, 2, 3)")


def subsat():
    """sub-saturation CompOSE layer: real counts and the reliable maximum."""
    s = _json("eos_rev5_subsat_summary.json")["rev5"]
    mr = s["max_errorbar_reliable"]; ma = s["max_errorbar_all"]
    return dict(n_points=s["n_points"], n_unreliable_any=s["n_unreliable"], n_AB_gt_10pct=s["n_AB_gt_10pct"],
                n_near_boundary=s["n_near_boundary"],
                max_all=upper(ma["dMhi_over_MR"], 3), Qloc_all=lower(ma["Qloc_hi"], 3),
                max_central=upper(s["max_central"]["dM_over_MR"], 3),
                max_reliable=upper(mr["dMhi_over_MR"], 3), Qloc_reliable=lower(mr["Qloc_hi"], 3),
                max_all_point=dict(eos=ma["eos"], T=ma["T"], n=ma["n"], AB_vs_schur=ma["AB_vs_schur"]),
                src="eos_rev5_subsat_summary.json:rev5")


def bar_subsat_fraction():
    """share of the bar dissipation from n < n_sat with the full-GR eigenfunction (and Cowling, for reference),
    1 - Edot_core/Edot_full = 1 - (L/Edot_full)/(L/Edot_core), per case; physical set, Lagrangian amplitude."""
    rows = _csv("remnant_rev4_modes_bar_GR.csv")
    key = lambda x: (x["model"], x["set"], x["M"], x["law"], x["Omax_kHz"], x["Op_over_Omax"], x["dM_profile"])
    full = {key(x): x for x in rows if x["amplitude"] == "Lagrangian"}
    core = {key(x): x for x in rows if x["amplitude"] == "Lagrangian,core"}
    out = {}
    for st in ("physical", "stress"):
        fr = defaultdict(list)
        at_min = {}
        for which in ("GR", "Cow"):
            c = f"LGW_over_Edot_{which}"
            ks = [k for k in full if k in core and k[1] == st]
            for k in ks:
                fr[which].append(1 - float(full[k][c]) / float(core[k][c]))
            kmin = min(ks, key=lambda k: float(full[k][c]))
            at_min[which] = dict(case=list(kmin), full=float(full[kmin][c]), core=float(core[kmin][c]),
                                 frac=1 - float(full[kmin][c]) / float(core[kmin][c]))
        out[st] = dict(GR=[min(fr["GR"]), float(np.median(fr["GR"])), max(fr["GR"])],
                       Cow=[min(fr["Cow"]), float(np.median(fr["Cow"])), max(fr["Cow"])], at_min=at_min,
                       n=len(fr["GR"]))
    out["src"] = "remnant_rev4_modes_bar_GR.csv (amplitude Lagrangian vs 'Lagrangian,core')"
    return out


def bar_GR_over_Cow_core_stress():
    """GR/Cowling gain for the core-only stress test."""
    b = _json("remnant_rev4_modes_bar_GR_summary.json")
    v = [b[f"Lagrangian,core|{t}|stress"][k] for t in ("cold", "hot") for k in ("ratio_GR_over_Cow_min",
                                                                                  "ratio_GR_over_Cow_max")]
    m = [b[f"Lagrangian,core|{t}|{s}"]["LGW_over_Edot_GR_min"] for t in ("cold", "hot") for s in ("physical",)]
    ms = [b[f"Lagrangian,core|{t}|stress"]["LGW_over_Edot_GR_min"] for t in ("cold", "hot")]
    return dict(gain=[lower(min(v), 2), upper(max(v), 2)], core_GR_min_physical=lower(min(m), 2),
                core_GR_min_stress=[lower(min(ms), 2), upper(max(ms), 2)],
                src="remnant_rev4_modes_bar_GR_summary.json")


def bar_backgrounds():
    """bar L_GW/Edot_max on all backgrounds (rev5_bar, extended in rev7 to hot FSU2/NL3/DD2)."""
    s = _json("remnant_rev5_bar_summary.json")
    bg = s.get("backgrounds", {})
    out = {k: dict(GR_min=lower(v["LGW_over_Edot_GR_min"], 2), argmin=v.get("argmin"))
           for k, v in bg.items() if k.startswith("ALL|")}
    per = {}
    for k, v in bg.items():
        if k.startswith("ALL|") or not isinstance(v, dict):
            continue
        per[k] = {kk: v[kk] for kk in v if "min" in kk}
    # extremes over every star of the background run, from the CSV (one row per star, law, profile)
    rows = _csv("remnant_rev5_bar_backgrounds.csv")
    f = lambda r, c: float(r[c])
    stars = sorted({(r["model"], r["background"], r["target"]) for r in rows})
    ext = dict(n_stars=len(stars), n_models=len({s[0] for s in stars}),
               n_hot_stars=sum(s[1].startswith("hot") for s in stars))
    for prof in ("own", "envelope"):
        R = [r for r in rows if r["dM_profile"] == prof]
        for col, key, rnd in (("LGW_over_Edot_Cow", "Cow_min", 2), ("tau_in_ms_GR", "tau_in_GR_ms", 2),
                              ("tau_sig_ms_GR", "tau_sig_GR_ms", 2), ("LGW_over_Edot_GR", "GR_min", 2)):
            w = min(R, key=lambda r: f(r, col))
            ext[f"{prof}_{key}"] = dict(lower(f(w, col), rnd), argmin=[w["model"], w["background"], w["target"]])
        band = [r for r in R if 2.5 <= float(r["f2_kHz"]) <= 3.5]
        for method in ("GR", "Cow"):
            ext[f"{prof}_band_{method}"] = nearest(min(f(r, "LGW_over_Edot_" + method) for r in band), 3)
        hot = [r for r in R if r["background"].startswith("hot")]
        w = min(hot, key=lambda r: f(r, "LGW_over_Edot_GR"))
        ext[f"{prof}_hot_GR_min"] = dict(lower(f(w, "LGW_over_Edot_GR"), 2),
                                         argmin=[w["model"], w["background"], w["target"]])
        # full-GR ratio at the star/law that sets the Cowling minimum
        wc = min(R, key=lambda r: f(r, "LGW_over_Edot_Cow"))
        ext[f"{prof}_GR_at_Cow_min"] = dict(lower(f(wc, "LGW_over_Edot_GR"), 2))
        g = [f(r, "LGW_over_Edot_GR") / f(r, "LGW_over_Edot_Cow") for r in R]
        ext[f"{prof}_GR_over_Cow"] = [lower(min(g), 2), upper(max(g), 2)]
        ext[f"{prof}_n_Cow_below_1"] = sum(f(r, "LGW_over_Edot_Cow") < 1 for r in R)
        ext[f"{prof}_n_rows"] = len(R)
    return dict(all=out, per=per, ext=ext,
                src="remnant_rev5_bar_summary.json:backgrounds; remnant_rev5_bar_backgrounds.csv")


def cr_ratios():
    """C&R ratios with the conservative numerator (min of 2 omega zeta_hat and the PRL formula)."""
    from .eos.rev5_table2 import cr_dM_both
    num = cr_dM_both()
    t = _json("eos_rev4_micro_tntyst_npemu_summary.json")
    out = dict(numerators={c: dict(zeta_hat=v["zeta_hat"], prl=v["prl"], used=v["used"]) for c, v in num.items()})
    for regime in ("npemu", "npe"):
        key = f"{regime}_nsat0.15_x2.0"
        b = t["bound_all"][key]; c = t["central"][key]["dM"]
        rr = {}
        for case, v in num.items():
            iv = regime == "npemu"
            rr[case] = dict(conservative=lower(v["used"] / b, 2, iv),
                            central=nearest(v["used"] / c, 2, iv) if c > 0 else None)
        out[f"TNTYST_{regime}"] = dict(bound_all=b, central=c, ratios=rr,
                                       interp_spread=[t["central"][key]["sane_min"], t["central"][key]["sane_max"]])
    # spread of npe over ALL variants (sign not resolved)
    tab = _json("eos_rev5_table2.json")
    e = tab["eos_at_2nsat"]
    all11 = {k: v["dM"] for k, v in e.items()}
    hi = max(all11.values()); lo = min(all11.values())
    up_int = lambda x: dict(value=x, rounded=float(math.ceil(x)), text=f"{math.ceil(x):d}", direction="up (upper bound)")
    out["all11"] = {case: dict(lo=lower(v["used"] / hi, 3), hi=up_int(v["used"] / lo) if v["used"] / lo >= 10
                               else upper(v["used"] / lo, 3)) for case, v in num.items()}
    # GW170817 context: EoSs with R_1.4 > 13.5 km excluded (Table I flag)
    disf = gw170817_disfavoured() & set(all11)
    keep = {k: v for k, v in all11.items() if k not in disf}
    hk = max(keep, key=keep.get)
    out["without_disfavoured"] = dict(excluded=sorted(disf), max_model=hk, max_dM=keep[hk],
                                      ratios={case: lower(v["used"] / keep[hk], 3) for case, v in num.items()},
                                      ratios_zeta_hat={case: lower(v["zeta_hat"] / keep[hk], 3)
                                                       for case, v in num.items()})
    cap = tab["cap"]
    out["cap"] = dict(at_2nsat_vs_TNTYST=lower(cap["at_2nsat"]["ratio_bound_all"], 2),
                      min_active_vs_TNTYST=lower(cap["min_active"]["ratio_bound_all"]["value"], 2),
                      at_2nsat_vs_11=lower(cap["at_2nsat"]["ratio_max11"], 2),
                      min_active_vs_11=lower(cap["min_active"]["ratio_max11"]["value"], 2))
    # npe TNTYST cap ratio
    bnpe = t["bound_all"]["npe_nsat0.15_x2.0"]
    out["cap"]["at_2nsat_vs_TNTYST_npe"] = lower(cap["cap_at_2nsat"] / bnpe, 2)
    return out


def gw170817_disfavoured():
    """EoSs whose R_1.4 exceeds 13.5 km (the flag of Table I), from results/eos_valid_*.json."""
    import glob
    out = set()
    for p in glob.glob(str(RESULTS / "eos_valid_*.json")):
        d = json.loads(open(p, encoding="utf-8").read())
        d = d.get("data", d)
        r = d.get("R14_km") or d.get("R_1.4_km") or d.get("R14")
        name = p.replace("\\", "/").split("/")[-1][len("eos_valid_"):-5]
        if r is not None and float(r) > 13.5:
            out.add(name)
    return out


def fisher_rho():
    """SNR needed to resolve the maximal viscous contribution, for an illustrative f2 = 3 kHz and a total
    amplitude damping time of 20 ms (Q_tot = pi f tau); sigma_Gamma/Gamma = 2/rho (gw_fisher_damped_sinusoid.csv)."""
    fg = _json("fullgr_rev4_modes_summary.json")
    f, tau = 3.0e3, 0.020
    Qtot = math.pi * f * tau
    r1 = 2 * fg["phys_Qmin"] / Qtot
    return dict(f2_Hz=f, tau_amp_s=tau, Q_tot=Qtot, rho_1sigma=nearest(r1, 2), rho_3sigma=nearest(3 * r1, 2),
                note="illustrative assumptions, not a literature value")


def cap_Qloc():
    """Q_loc range for the PRD cap, Delta M/M_R = 1.2-5.7."""
    q = lambda x: 2 * math.sqrt(1 + x) / x
    return dict(dM_over_MR=[1.2, 5.7], Qloc=[lower(q(5.7), 2), upper(q(1.2), 2)])


def radial_crust():
    """radial F-mode survey estimate with the sub-saturation Delta M added below the glue point
    (results/modes_rev7_radial_crust.csv, src/via1/modes/rev7_radial_crust.py).  Reported: the largest relative
    decrease of Q_min, 1 - Q_X/Q_core, per variant X, over the physical (no IUFSU) and stress sets, in the survey
    window 1.2 Msun <= M <= 0.97 Mmax and over all masses; the largest crust share of the compressional integral; the
    unchanged global minima near M_max."""
    rows = _csv("modes_rev7_radial_crust.csv")
    phys = {"SLy4", "DD2", "FSU2", "NL3", "SFHo_tab", "DD2_tab"}
    stress = {"SLy4_L106", "SLy4_L76"}
    mmax = defaultdict(float)
    for x in rows:
        mmax[x["model"]] = max(mmax[x["model"]], float(x["M"]))
    var = [k[len("Qmin_"):] for k in rows[0] if k.startswith("Qmin_") and k not in ("Qmin_core",
                                                                                   "Qmin_core_sequences_csv")]
    out = {}
    for setname, names in (("physical", phys), ("stress", stress)):
        for win, cond in (("window", lambda x: 1.2 <= float(x["M"]) <= 0.97 * mmax[x["model"]]),
                          ("all", lambda x: True)):
            sel = [x for x in rows if x["model"] in names and cond(x)]
            dec = {v: max(1 - float(x["Qmin_" + v]) / float(x["Qmin_core"]) for x in sel) for v in var}
            out[f"{setname}|{win}"] = dict(
                n=len(sel), max_decrease={v: upper(d * 100, 2) for v, d in dec.items()},
                E_share_crust_max=upper(100 * max(float(x["E_share_crust"]) for x in sel), 2),
                Qcore_min=min(float(x["Qmin_core"]) for x in sel),
                Qmin_envB_min=min(float(x["Qmin_B_envelope_0.184"]) for x in sel))
    lowM = min((x for x in rows if x["model"] in phys), key=lambda x: float(x["M"]))
    out["lowest_mass_physical"] = {k: lowM[k] for k in ("model", "M", "Qmin_core", "Qmin_A_all_0.1003",
                                                        "Qmin_B_envelope_0.184", "E_share_crust")}
    out["src"] = "modes_rev7_radial_crust.csv"
    return out


def compose_npemu():
    """CompOSE SFHo / HS(DD2) with muons added (results/eos_rev7_compose_npemu_summary.json): maxima of
    Delta M/M_R (rounded up), Q_loc minima at n0, 2n0, 3n0 over the cold/transparent maps and the finite-T steady
    state (rounded down), the shift factors and the muon factors, and the validation checks V2, V3."""
    try:
        s = _json("eos_rev7_compose_npemu_summary.json")
    except FileNotFoundError:
        return dict(note="missing")
    tabs = ("SFHo_tab", "DD2_tab")
    mx = max(s[f"maps|{t}|npemu"]["dMMR_max"] for t in tabs)
    mxs = s["shift|both"]["dMMR_shift_max"]
    q = {n: min([s[f"maps|{t}|npemu"][f"Qloc_min_n{n}"] for t in tabs] + [s["shift|both"][f"Qshift_min_n{n}"]])
         for n in (1, 2, 3)}
    fac = s["shift|both"]["factor_range"]
    mu = [min(s[f"maps|{t}|muon_factor_dM"][0] for t in tabs), max(s[f"maps|{t}|muon_factor_dM"][1] for t in tabs)]
    c = s["checks"]
    return dict(dMMR_max=upper(mx, 2), dMMR_shift_max=upper(mxs, 2),
                per_table={t: upper(s[f"maps|{t}|npemu"]["dMMR_max"], 3) for t in tabs},
                Qloc_n1=lower(q[1], 2), Qloc_n2=lower(q[2], 2), Qloc_n3=lower(q[3], 2),
                shift_factor=[lower(fac[0], 2), upper(fac[1], 3)], muon_factor=[lower(mu[0], 2), upper(mu[1], 2)],
                V2_dM=upper(100 * max(c[f"{t}|V2_max_abs_rel_dM"] for t in tabs), 2),
                V3_vs_DD2rmf=upper(100 * max(abs(x) for x in c["DD2_tab|V3_vs_DD2rmf_rel"]), 2),
                raw=s, src="eos_rev7_compose_npemu_summary.json")


def local_Q_T():
    """local Q_min at 2 n0 / 3 n0 for T <= 5 and T = 10 MeV (rev3_separate_stress.json)."""
    return _json("rev3_separate_stress.json")


def k2_corner():
    """Margin of the certified upper bound K2 <= (1 - kappa_* A^2)^(1/2), kappa_* = 0.0154, at the
    corner (q_eff, A) = (4.8, 0.3): Arb point value (src/via1/bounds/k2_arb.py) and 30-digit quadrature
    (src/via1/bounds/k2_power.py).  Needs python-flint; skipped with a note otherwise."""
    try:
        from .bounds.k2_arb import K2_point_arb
        from .bounds.k2_power import K2_mp
    except ImportError as e:  # pragma: no cover
        return dict(note=f"skipped: {e}")
    q, A, kap = 4.8, 0.3, 0.0154
    kq = float(K2_mp(q, A, dps=30))
    ka = K2_point_arb(q, A)
    bound = math.sqrt(1 - kap * A * A)
    return dict(q_eff=q, A=A, K2_quadrature=kq, K2_arb=str(ka), bound=bound, margin=nearest(bound - kq, 2),
                src="k2_arb.K2_point_arb, k2_power.K2_mp")


def revised_checks():
    peaks = _csv("eos_kinetic_peaks.csv")
    disk = _csv("eos_kinetic_disk.csv")
    closures = _csv("eos_closures.csv")
    radial = _csv("modes_variational.csv")
    box = _json("rev4_math_k2_arb.json")["box"]
    return dict(
        anomalous=nearest(100*(max(float(r["ratio"]) for r in closures)-1),3),
        weight=nearest(min(float(r["weight"]) for r in closures),4),
        radial_poly=upper(max(float(r["fraction"]) for r in radial if r["model"]=="polytrope"),3),
        radial_nucl=upper(max(float(r["fraction"]) for r in radial if r["model"]!="polytrope"),3),
        k2=upper(box["K2_upper_max_A_ge_Amin"], 5),
        eta=nearest(max(float(r["sector_K"]) for r in peaks), 4),
        change=upper(max(abs(float(r["change"])) for r in peaks), 2),
        Q=lower(min(float(r["Q_direct"]) for r in peaks), 4),
        Q_disk=lower(min(float(r["Q_disk"]) for r in disk), 3),
        peak=upper(max(float(r["peak_over_half"]) for r in peaks), 3),
        gap=lower(min(float(r["pole_gap2"]) for r in peaks), 3),
        residue=lower(min(float(r["residue_test"]) for r in peaks), 3))


def build():
    out = dict(
        R5_2=r52_roundings(), tau_visc=tau_visc(), chan=chan_count(), radial_ratio=radial_ratios(),
        channel_sum=channel_sum(), subsat=subsat(), bar_subsat=bar_subsat_fraction(),
        bar_core_stress=bar_GR_over_Cow_core_stress(), bar_backgrounds=bar_backgrounds(), cr=cr_ratios(),
        fisher=fisher_rho(), cap_Qloc=cap_Qloc(), radial_crust=radial_crust(), compose_npemu=compose_npemu(),
        separate_stress=local_Q_T(), k2_corner=k2_corner(), revised=revised_checks())
    save_json("rev7_numbers.json", out, __file__, dict(rounding="lower bounds down, upper bounds up"))
    return out


# ------------------------------------------------------------------------------------- Table of quoted numbers (results/quoted_numbers.md)
_DIR = {"down (lower bound)": "down", "up (upper bound)": "up", "nearest (central value)": "nearest"}


def _get(d, path):
    for k in path:
        d = d[k]
    return d


def _tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def tex_rows(out):
    """(quantity, rounded text, unrounded value, direction, source) for the quoted numbers, read from build()."""
    rows = []

    def add(label, path, src=None, unit=""):
        try:
            d = _get(out, path)
        except (KeyError, TypeError, IndexError):
            return
        if not isinstance(d, dict) or "text" not in d:
            return
        s = src or d.get("src") or ""
        for k in range(len(path) - 1, 0, -1):      # inherit the source of the enclosing entry
            if s:
                break
            par = _get(out, path[:k])
            s = par.get("src", "") if isinstance(par, dict) else ""
        rows.append((label, d["text"] + unit, f"{d['value']:.6g}", _DIR.get(d["direction"], d["direction"]), s))

    add("Zero perturbed input, peak excess [%]", ("revised","anomalous"), "eos_closures.csv")
    add("Zero perturbed input, negative weight", ("revised","weight"), "eos_closures.csv")
    add("Variational test, polytrope", ("revised","radial_poly"), "modes_variational.csv")
    add("Variational test, realistic", ("revised","radial_nucl"), "modes_variational.csv")
    add(r"$K_2$ upper bound, $A\ge0.05$", ("revised","k2"), "rev4_math_k2_arb.json")
    add(r"Sector disk $Q$ lower bound", ("revised","Q_disk"), "eos_kinetic_disk.csv")
    for name, label in [("eta",r"maximum $\eta(K)$"),("change","maximum absolute relative peak change"),
                        ("Q",r"minimum $Q$"),("peak",r"maximum $2\,{\rm Im} M/\Delta M$"),
                        ("gap",r"minimum $t^2-4$"),("residue",r"minimum $b_1(t-b_1)-1$")]:
        add("108 states, " + label, ("revised",name), "eos_kinetic_peaks.csv")
    R = ("R5_2",)
    add(r"$\max\Delta M/M_R$, cold/transparent, physical", R + ("phys_dMMR_cold",))
    add(r"same, with finite-$T$ shift", R + ("phys_dMMR_shift",))
    add(r"$\max\Delta M/M_R$, trapped, physical", R + ("phys_dMMR_trapped",))
    add(r"$\max\Delta M/M_R$, cold, stress $L=106$", R + ("stress_dMMR_cold",))
    add(r"$\max\Delta M/M_R$, trapped, stress $L=106$", R + ("stress_dMMR_trapped",))
    for n in (2, 3):
        for T in (5, 10):
            add(rf"$Q_{{\min,\rm loc}}$, ${n}n_0$, $T\le{T}$~MeV, physical", R + (f"Qloc_phys_n{n}_T{T}",))
        add(rf"$Q_{{\min,\rm loc}}$, ${n}n_0$, $T\le5$~MeV, stress", R + (f"Qloc_stress_n{n}_T5",))
    add(r"f-mode $F_c$, full GR, physical", R + ("phys_Fc_fullgr",))
    add(r"f-mode $Q_{\min}$, full GR, physical", R + ("phys_Qmin_fullgr",))
    add(r"f-mode $F_c$, full GR, stress", R + ("stress_Fc_fullgr",))
    add(r"f-mode $Q_{\min}$, full GR, stress", R + ("stress_Qmin_fullgr",))
    T_ = ("tau_visc",)
    add(r"$\tau_{\rm visc}$ [s], full GR, $f_2=3.5$~kHz", T_ + ("phys", "tau_s_at_3p5kHz"), out["tau_visc"]["src"])
    add(r"$\tau_{\rm visc}$ [s], full GR, $f_2=2.5$~kHz", T_ + ("phys", "tau_s_at_2p5kHz"), out["tau_visc"]["src"])
    add(r"$\tau_{\rm visc}$ [s], stress, $3.5$~kHz", T_ + ("stress", "tau_s_at_3p5kHz"), out["tau_visc"]["src"])
    add(r"$\tau_{\rm visc}$ [s], stress, $2.5$~kHz", T_ + ("stress", "tau_s_at_2p5kHz"), out["tau_visc"]["src"])
    add(r"$\tau_{\rm visc}$ [ms], Cowling, $3.5$~kHz", T_ + ("cowling_window", "tau_ms_at_3p5kHz"),
        out["tau_visc"]["src"])
    add(r"$\tau_{\rm visc}$ [ms], Cowling, $2.5$~kHz", T_ + ("cowling_window", "tau_ms_at_2p5kHz"),
        out["tau_visc"]["src"])
    add(r"$M\omega(\Lambda)$ vs Ref.~[Chan] [\%], " + f"{out['chan']['n_stars']} stars", ("chan", "max_abs_dev"),
        out["chan"]["src"])
    rr = out["radial_ratio"]
    add(r"radial: free bound/survey, sequences (min)", ("radial_ratio", "survey", "ratio_all", 0), rr["survey"]["src"])
    add(r"radial: free bound/survey, sequences (max)", ("radial_ratio", "survey", "ratio_all", 1), rr["survey"]["src"])
    add(r"radial: free bound/survey, 18 test modes (min)", ("radial_ratio", "realistic_test", "ratio", 0),
        rr["realistic_test"]["src"])
    add(r"radial: free bound/survey, 18 test modes (max)", ("radial_ratio", "realistic_test", "ratio", 1),
        rr["realistic_test"]["src"])
    add(r"per-channel sum overestimate [\%] (min)", ("channel_sum", "overestimate_percent", 0))
    add(r"per-channel sum overestimate [\%] (max)", ("channel_sum", "overestimate_percent", 1),
        out["channel_sum"]["src"])
    S = ("subsat",)
    add(r"sub-sat.\ $\max\Delta M/M_R$, all points", S + ("max_all",))
    add(r"sub-sat.\ $Q_{\rm loc}$, all points", S + ("Qloc_all",))
    add(r"sub-sat.\ $\max\Delta M/M_R$, reliable", S + ("max_reliable",))
    add(r"sub-sat.\ $Q_{\rm loc}$, reliable", S + ("Qloc_reliable",), out["subsat"]["src"])
    add(r"bar $L_{\rm GW}/\dot E_{\max}$, $n\ge n_{\rm sat}$, Cowling", R + ("bar_core_Cow_min",))
    add(r"bar $L_{\rm GW}/\dot E_{\max}$, $n\ge n_{\rm sat}$, full GR", R + ("bar_core_GR_min",))
    add(r"bar $\tau_{\rm visc}$ [s], Cowling, inertial", R + ("bar_tau_Cow_s",))
    add(r"bar $\tau_{\rm visc}$ [s], full GR, inertial", R + ("bar_tau_GR_s",))
    add(r"bar $\tau_{\rm visc}$ [ms], stress, envelope, Cowling", R + ("bar_tau_stress_env_Cow_ms",))
    add(r"bar GR/Cowling gain, stress, $n\ge n_{\rm sat}$ (min)", ("bar_core_stress", "gain", 0))
    add(r"bar GR/Cowling gain, stress, $n\ge n_{\rm sat}$ (max)", ("bar_core_stress", "gain", 1),
        out["bar_core_stress"]["src"])
    for k, v in sorted(out.get("bar_backgrounds", {}).get("all", {}).items()):
        if isinstance(v, dict) and "GR_min" in v and isinstance(v["GR_min"], dict):
            add(rf"bar $L_{{\rm GW}}/\dot E_{{\max}}$, full GR, {_tex(k)}", ("bar_backgrounds", "all", k, "GR_min"),
                out["bar_backgrounds"]["src"])
    E = ("bar_backgrounds", "ext")
    bsrc = "remnant_rev5_bar_backgrounds.csv"
    for prof in ("own", "envelope"):
        for method in ("GR", "Cow"):
            add(f"Bar minimum, 2.5--3.5 kHz, {prof}, {method}", E + (f"{prof}_band_{method}",), bsrc)
        add(rf"bar backgrounds, {prof}: full GR, hot stars", E + (f"{prof}_hot_GR_min",), bsrc)
        add(rf"bar backgrounds, {prof}: Cowling", E + (f"{prof}_Cow_min",), bsrc)
        add(rf"bar backgrounds, {prof}: full GR at the Cowling minimum", E + (f"{prof}_GR_at_Cow_min",), bsrc)
        add(rf"bar backgrounds, {prof}: GR/Cowling (min)", E + (f"{prof}_GR_over_Cow", 0), bsrc)
        add(rf"bar backgrounds, {prof}: GR/Cowling (max)", E + (f"{prof}_GR_over_Cow", 1), bsrc)
        add(rf"bar backgrounds, {prof}: $\tau_{{\rm visc}}$ [ms], full GR, inertial", E + (f"{prof}_tau_in_GR_ms",),
            bsrc)
        add(rf"bar backgrounds, {prof}: $\tau_{{\rm visc}}$ [ms], full GR, fluid frame",
            E + (f"{prof}_tau_sig_GR_ms",), bsrc)
    C = ("cr",)
    for case in ("low", "medium", "high"):
        add(rf"C\&R {case}: $\div\Delta M_{{\rm TNTYST}}$ ($npe\mu$, bound)",
            C + ("TNTYST_npemu", "ratios", case, "conservative"), "eos_rev4_micro_tntyst_npemu_summary.json")
        add(rf"C\&R {case}: $\div\Delta M_{{\rm TNTYST}}$ ($npe\mu$, central)",
            C + ("TNTYST_npemu", "ratios", case, "central"), "eos_rev4_micro_tntyst_npemu_summary.json")
        add(rf"C\&R {case}: $\div\Delta M_{{\rm TNTYST}}$ ($npe$, bound)",
            C + ("TNTYST_npe", "ratios", case, "conservative"), "eos_rev4_micro_tntyst_npemu_summary.json")
        add(rf"C\&R {case}: $\div\max\Delta M_{{11}}$", C + ("all11", case, "lo"), "eos_rev5_table2.json")
        add(rf"C\&R {case}: $\div\max\Delta M$ without GW170817-disfavoured", C + ("without_disfavoured", "ratios", case),
            "eos_rev5_table2.json; eos_valid_*.json")
    for k, lab in (("at_2nsat_vs_TNTYST", r"PRD cap $\div\Delta M_{\rm TNTYST}$, $2n_{\rm sat}$"),
                   ("min_active_vs_TNTYST", r"PRD cap $\div\Delta M_{\rm TNTYST}$, active region"),
                   ("at_2nsat_vs_11", r"PRD cap $\div\max\Delta M_{11}$, $2n_{\rm sat}$"),
                   ("min_active_vs_11", r"PRD cap $\div\max\Delta M_{11}$, active region")):
        add(lab, C + ("cap", k), "eos_rev5_table2.json")
    add(r"PRD cap: $Q_{\rm loc}$ (min)", ("cap_Qloc", "Qloc", 0), "analytic, $\\Delta M/M_R=5.7$")
    add(r"PRD cap: $Q_{\rm loc}$ (max)", ("cap_Qloc", "Qloc", 1), "analytic, $\\Delta M/M_R=1.2$")
    add(r"$\rho$ for $1\sigma$ ($f_2=3$~kHz, 20~ms)", ("fisher", "rho_1sigma"), "fullgr_rev4_modes_summary.json")
    add(r"$\rho$ for $3\sigma$", ("fisher", "rho_3sigma"), "fullgr_rev4_modes_summary.json")
    rc = out.get("radial_crust", {})
    for key, lab in (("physical|window", "physical"), ("stress|window", "stress")):
        for v, d in sorted(rc.get(key, {}).get("max_decrease", {}).items()):
            add(rf"radial $Q_{{\min}}$ decrease [\%], crust {_tex(v)}, {lab}",
                ("radial_crust", key, "max_decrease", v), "modes_rev7_radial_crust.csv")
        add(rf"radial: crust share of compression [\%], {lab}", ("radial_crust", key, "E_share_crust_max"),
            "modes_rev7_radial_crust.csv")
    for k, lab in (("dMMR_max", r"CompOSE $npe\mu$: $\max\Delta M/M_R$"),
                   ("dMMR_shift_max", r"CompOSE $npe\mu$: $\max\Delta M/M_R$, finite-$T$ shift"),
                   ("Qloc_n1", r"CompOSE $npe\mu$: $Q_{\min,\rm loc}(n_0)$"),
                   ("Qloc_n2", r"CompOSE $npe\mu$: $Q_{\min,\rm loc}(2n_0)$"),
                   ("Qloc_n3", r"CompOSE $npe\mu$: $Q_{\min,\rm loc}(3n_0)$"),
                   ("V3_vs_DD2rmf", r"HS(DD2) $npe\mu$ vs DD2 RMF [\%]")):
        add(lab, ("compose_npemu", k))
    add(r"$K_2$ certificate margin at $(4.8,0.3)$", ("k2_corner", "margin"), "k2\\_arb.py, k2\\_power.py")
    return rows


def _md(s):
    """LaTeX label -> GitHub Markdown (inline $...$ math is kept; GitHub renders it)."""
    s = str(s)
    for a, b in ((r"\%", "%"), (r"\&", "&"), (r"\_", "_"), (r"\ ", " "), ("~", " "), ("|", r"\|"),
                 (r"\path{", "{"), (r"\texttt{", "{")):
        s = s.replace(a, b)
    return s


def write_md(out, md_path=None, csv_path=None):
    """Table of selected numbers quoted in the paper: results/quoted_numbers.md (rendered on GitHub) and .csv."""
    from pathlib import Path
    from .provenance import meta, save_csv
    md_path = Path(md_path) if md_path else RESULTS / "quoted_numbers.md"
    rows = tex_rows(out)
    m = meta(__file__)
    lines = ["# Quoted numbers and their sources", "",
             "Key numerical results with their values before rounding, the rounding direction "
             "(lower bounds down, upper bounds up, central values to nearest) and the result file in `results/` "
             "(or script) it comes from. Generated by `src/via1/rev7_numbers.py` -- do not edit by hand.", "",
             f"Provenance: commit `{m['commit']}`, {m['date']}. Machine-readable: `results/rev7_numbers.json`, "
             "`results/quoted_numbers.csv`.", "",
             "| Quantity | Quoted | Unrounded | Rounded | Source |", "|---|---:|---:|---|---|"]
    for lab, txt, val, dr, src in rows:
        lines.append(f"| {_md(lab)} | {txt} | {val} | {dr} | `{_md(src)}` |")
    md_path.parent.mkdir(exist_ok=True)
    md_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    if csv_path is None:
        save_csv("quoted_numbers.csv", [dict(quantity=_md(l), quoted=t, unrounded=v, rounded=d, source=_md(sr))
                                        for l, t, v, d, sr in rows], __file__)
    return md_path


if __name__ == "__main__":
    o = build()
    print("wrote", write_md(o))
    print(json.dumps({k: v for k, v in o.items() if k not in ("radial_crust", "compose_npemu", "separate_stress")},
                     indent=1, default=str)[:20000])
