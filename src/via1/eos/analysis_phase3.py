"""Phase 3 aggregation: admissibility, n0/2n0/3n0 table, Harris check, Chabanov-Rezzolla translation,
global maxima, isothermal-vs-isentropic, main figure figures/eos_Qmin_local.pdf.

    python -m via1.eos.analysis_phase3      (after run_phase3 for every model and zero_scan)
"""
from __future__ import annotations
import json, glob, csv
from pathlib import Path
import numpy as np
from .constants import N0, zeta_max_cgs, dM_from_zeta_cgs
from .harris import Parabolic, dM_n0_harris, tau_min_n0_harris
from .matter import Matter
from .tables import get_matter
from ..provenance import save_csv, save_json, RESULTS, ROOT

FIG = ROOT / "figures"
W1K = 2 * np.pi * 1e3


def read_csv(p):
    with open(p) as f:
        lines = [l for l in f if not l.startswith("#")]
    rows = list(csv.DictReader(lines))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = v
        out.append(d)
    return out


def load():
    maps, valid = {}, {}
    for p in sorted(RESULTS.glob("eos_map_*.csv")):
        maps[p.stem[len("eos_map_"):]] = read_csv(p)
    for p in sorted(RESULTS.glob("eos_valid_*.json")):
        valid[p.stem[len("eos_valid_"):]] = json.loads(p.read_text())["data"]
    return maps, valid


def admissible(v):
    s = v.get("saturation")
    reasons = []
    if v["Mmax"] < 2.0:
        reasons.append(f"Mmax={v['Mmax']:.3f}<2.0")
    if not v["causal_up_to_Mmax"]:
        reasons.append("acausal below n_c(Mmax)")
    if s is not None:
        if not (0.145 <= s["n0"] <= 0.170): reasons.append("n0")
        if not (-16.6 <= s["EA"] <= -15.5): reasons.append("E/A")
        if not (200 <= s["K"] <= 300): reasons.append("K")
        if not (28 <= s["J"] <= 38): reasons.append("J")
    note = "R1.4>13.5 km (disfavoured by GW170817 tidal deformability)" if v["R14"] > 13.5 else ""
    return (len(reasons) == 0), ";".join(reasons), note


def main():
    maps, valid = load()
    # ------------------------------------------------ validation table
    vrows = []
    for m, v in valid.items():
        ok, why, note = admissible(v)
        s = v.get("saturation") or {}
        vrows.append(dict(model=m, n0=s.get("n0", np.nan), EA=s.get("EA", np.nan), K=s.get("K", np.nan),
                          J=s.get("J", np.nan), L=s.get("L", np.nan), Ksym=s.get("Ksym", np.nan),
                          Mmax=v["Mmax"], nc_Mmax=v["nc_Mmax"], R14=v["R14"], n_acausal=v["n_acausal_U"] or np.nan,
                          causal_to_Mmax=v["causal_up_to_Mmax"], admissible=ok, fail=why, note=note))
    save_csv("eos_validation.csv", vrows, __file__)
    adm = {r["model"]: r["admissible"] for r in vrows}

    # ------------------------------------------------ n0, 2n0, 3n0 table
    trows = []
    for m, rows in maps.items():
        for r in rows:
            if any(abs(r["n_n0"] - x) < 1e-6 for x in (1.0, 2.0, 3.0)):
                trows.append(dict(model=m, admissible=adm.get(m), regime=r["regime"], YL=r["YL"], T=r["T"],
                                  n_n0=r["n_n0"], Yp=r["Yp"], Ymu=r["Ymu"], M_R=r["M_R"], dM=r["dM"],
                                  dM_over_MR=r["dM_over_MR"], Qmin=r["Qmin"],
                                  dM_ch_e_over_MR=r["dM_ch0"] / r["M_R"], dM_ch_mu_over_MR=r["dM_ch1"] / r["M_R"],
                                  dMT_over_MRT=r["dMT_over_MRT"], Qmin_T=r["Qmin_T"],
                                  zeta_max_1kHz=float(zeta_max_cgs(r["dM"]))))
    save_csv("eos_table_n0_2n0_3n0.csv", trows, __file__,
             dict(note="Qmin = 2 sqrt(M_R M_U)/dM (isentropic); _T: isothermal; zeta_max = dM/(2 omega), 1 kHz"))

    # ------------------------------------------------ global maxima, ranges
    summ = {}
    cats = {"cold_npemu": lambda m, r: r["regime"] == "cold_npemu" or (m.endswith("_tab") and r["regime"] == "cold_npe"),
            "cold_npe": lambda m, r: r["regime"] == "cold_npe",
            "transparent": lambda m, r: r["regime"].startswith("transparent"),
            "trapped": lambda m, r: r["regime"] == "trapped"}
    for cat, sel in cats.items():
        for x in (1.0, 2.0, 3.0):
            vals = [(r["dM_over_MR"], r["Qmin"], m, r["T"], r["YL"]) for m, rows in maps.items() if adm.get(m)
                    for r in rows if sel(m, r) and abs(r["n_n0"] - x) < 1e-6]
            if not vals:
                continue
            q = np.array([v[1] for v in vals]); d = np.array([v[0] for v in vals])
            i = int(np.argmin(q))
            summ[f"{cat}@{x:g}n0"] = dict(Qmin_min=float(q.min()), Qmin_max=float(q.max()),
                                          dM_MR_max=float(d.max()), dM_MR_min=float(d.min()),
                                          argmin=vals[i][2:], N=len(vals))
    allv = [(r["dM_over_MR"], m, r["regime"], r["n_n0"], r["T"], r["YL"]) for m, rows in maps.items()
            for r in rows if 1.0 - 1e-9 <= r["n_n0"] <= 4.0 + 1e-9]
    gmax = max(allv)
    allv_adm = [v for v in allv if adm.get(v[1])]
    gmax_adm = max(allv_adm)
    # isothermal vs isentropic in transparent regime
    ratios = [(r["dM_T"] / r["dM"], m, r["T"], r["n_n0"]) for m, rows in maps.items() for r in rows
              if r["regime"].startswith("transparent") and r["dM"] > 0]
    rr = np.array([v[0] for v in ratios])
    summ["global_max_dM_over_MR_1to4n0_all_models"] = dict(value=gmax[0], where=gmax[1:])
    summ["global_max_dM_over_MR_1to4n0_admissible"] = dict(value=gmax_adm[0], where=gmax_adm[1:])
    summ["transparent_isothermal_over_isentropic_dM"] = dict(min=float(rr.min()), max=float(rr.max()),
                                                           median=float(np.median(rr)))
    save_json("eos_summary.json", summ, __file__)

    # ------------------------------------------------ Harris (2025) check at n0
    hrows = []
    for J, L, Ks in [(32.0, 46.0, -120.0), (32.0, 60.0, -100.0), (31.7, 55.0, -93.0), (32.0, 80.0, 0.0),
                     (35.0, 106.0, 50.0), (30.0, 40.0, -150.0)]:
        o = Matter(Parabolic(J=J, L=L, Ksym=Ks), "npe").moduli(0.16, 0.0)
        d, x = dM_n0_harris(J, L)
        hrows.append(dict(J=J, L=L, Ksym=Ks, x_num=o["Y"][0], x_harris=x, dM_num=o["dM"], dM_harris=d,
                          ratio=o["dM"] / d, zeta_max_1kHz_num=float(zeta_max_cgs(o["dM"])),
                          zeta_max_1kHz_harris=float(zeta_max_cgs(d)),
                          tau_min_num_s=2 * o["M_U"] / (W1K * o["dM"]),
                          tau_min_harris_s=tau_min_n0_harris(J, L, 230.0, Ks, W1K), dM_over_MR=o["dM"] / o["M_R"]))
    for m in ("SLy4", "DD2", "IUFSU", "FSU2"):
        o = get_matter(m, "npe").moduli(0.16, 0.0)
        s = valid[m]["saturation"]
        d, x = dM_n0_harris(s["J"], s["L"])
        hrows.append(dict(J=s["J"], L=s["L"], Ksym=s["Ksym"], x_num=o["Y"][0], x_harris=x, dM_num=o["dM"],
                          dM_harris=d, ratio=o["dM"] / d, zeta_max_1kHz_num=float(zeta_max_cgs(o["dM"])),
                          zeta_max_1kHz_harris=float(zeta_max_cgs(d)), tau_min_num_s=2 * o["M_U"] / (W1K * o["dM"]),
                          tau_min_harris_s=tau_min_n0_harris(s["J"], s["L"], s["K"], s["Ksym"], W1K),
                          dM_over_MR=o["dM"] / o["M_R"], model=f"{m} (full functional, npe)"))
    for r in hrows:
        r.setdefault("model", "Parabolic (Harris Eqs. 5-7)")
    save_csv("eos_harris_check.csv", hrows, __file__, dict(n=0.16, f_Hz=1e3))

    # ------------------------------------------------ Chabanov & Rezzolla 2023 translation
    crows = []
    nsat_CR = 0.15
    # their own model: dM = 2 m_b k_e n (n dYeq/dn)^2 with k_e = 0.6 c^2, Yeq piecewise linear (Table I)
    mb = 939.565
    for lab, zhat, Yend in (("low", 0.4e30, 7 * 0.04625), ("medium", 1.0e30, 0.5), ("high", 2.4e30, 0.75)):
        dM = float(dM_from_zeta_cgs(zhat))
        slope = (Yend - 0.04625) / (7 - 1)                       # dYeq / d(n/nsat)
        n = 2 * nsat_CR
        dM_model = 2 * mb * 0.6 * n * (2 * slope) ** 2
        for m in ("SLy4", "SFHo_tab", "DD2", "FSU2", "IUFSU", "SLy4_L76", "SLy4_L106"):
            # M_R of OUR EoS at 2 nsat(CR) = 0.30 fm^-3 (TNTYST itself is not available here)
            mm = get_matter(m, "npe" if m.endswith("_tab") else "npemu")
            o = mm.moduli(n, 0.0)
            MR, MU_micro = o["M_R"], o["M_U"]
            crows.append(dict(case=lab, zeta_hat=zhat, dM_implied=dM, dM_CRmodel_recomputed=dM_model,
                              zeta_from_CRmodel=float(zeta_max_cgs(dM_model)), eos_for_MR=m, n=n, M_R=MR,
                              dM_over_MR=dM / MR, Qmin_local=2 * np.sqrt(MR * (MR + dM)) / dM,
                              micro_dM_over_MR_same_eos=o["dM"] / MR))
    for dL, nm in ((0.0, "SLy4"), (30.0, "SLy4_L76"), (60.0, "SLy4_L106")):
        o = get_matter(nm, "npemu").moduli(2 * N0, 0.0)
        crows.append(dict(case=f"seed convention 2n0=0.32, {nm}", zeta_hat=np.nan, dM_implied=np.nan,
                          dM_CRmodel_recomputed=np.nan, zeta_from_CRmodel=float(zeta_max_cgs(o["dM"])),
                          eos_for_MR=nm, n=2 * N0, M_R=o["M_R"], dM_over_MR=np.nan, Qmin_local=o["Qmin"],
                          micro_dM_over_MR_same_eos=o["dM"] / o["M_R"]))
    save_csv("eos_CR_translation.csv", crows, __file__,
             dict(note="Chabanov & Rezzolla arXiv:2307.10464: zeta_hat at 2 nsat (nsat=0.15 fm^-3), 1 kHz; "
                       "their EoS is TNTYST cold slice + Gamma_th=1.7 + k_e(Ye-Yeq)^2, k_e=0.6 c^2"))
    figure(maps, adm)
    print(json.dumps(summ, indent=1, default=str))


def _pure_python_fonttools():
    """Windows: the repo path is long enough that fontTools' compiled .pyd extensions fail to load
    (MAX_PATH). Load the pure-Python sources of those modules instead (same functionality)."""
    import importlib.util, sys, os
    import fontTools
    base = os.path.dirname(fontTools.__file__)
    for mod in ("misc.bezierTools", "pens.momentsPen", "cu2qu.cu2qu", "qu2cu.qu2cu", "varLib.iup",
                "feaLib.lexer"):
        name = "fontTools." + mod
        path = os.path.join(base, *mod.split(".")) + ".py"
        if name in sys.modules or not os.path.exists(path):
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec); sys.modules[name] = m
        try:
            spec.loader.exec_module(m)
        except Exception:
            del sys.modules[name]


def figure(maps, adm):
    _pure_python_fonttools()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True, "legend.fontsize": 6.2, "lines.linewidth": 1.2,
                         "pdf.fonttype": 42})
    C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

    def cold(m):
        p = RESULTS / (f"eos_tab_cold_npemu_{m}.csv" if not m.endswith("_tab") else f"eos_tab_cold_npe_{m}.csv")
        rows = read_csv(p)
        n = np.array([r["n"] for r in rows]) / N0; q = np.array([r["Qmin"] for r in rows])
        s = (n >= 0.9) & (n <= 4.05) & np.isfinite(q)
        return n[s], q[s]

    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.6), sharex=True, gridspec_kw=dict(hspace=0.06))
    ax = axs[0]
    fams = [("SLy4 (L=46)", ["SLy4"], C[0]),
            (r"FSU2$\omega\rho$ (L=40-113)", ["FSU2", "FSU2wr_0.02", "FSU2wr_0.04", "FSU2wr_0.06"], C[1]),
            (r"NL3$\omega\rho$ (L=37-118)", ["NL3", "NL3wr_0.03", "NL3wr_0.06"], C[6])]
    for lab, ms, col in fams:
        curves = [cold(m) for m in ms if (RESULTS / f"eos_tab_cold_npemu_{m}.csv").exists()]
        if not curves:
            continue
        ng = np.linspace(1.0, 4.0, 200)
        Q = np.array([np.exp(np.interp(ng, c[0], np.log(c[1]))) for c in curves])
        ax.fill_between(ng, Q.min(0), Q.max(0), color=col, alpha=0.22, lw=0)
        ax.plot(ng, Q.min(0), color=col, lw=1.0, label=lab)
    # round-2 revision: only admissible npe-mu EoSs from our own code (CompOSE tables are npe-only and SFHo sits
    # near a zero of A at 2 n_sat; IUFSU has M_max < 2 Msun)
    for m, col, ls, lab in (("DD2", C[2], "-", r"DD2 ($npe\mu$)"),):
        if (RESULTS / (f"eos_tab_cold_npe_{m}.csv" if m.endswith("_tab") else f"eos_tab_cold_npemu_{m}.csv")).exists():
            n, q = cold(m)
            ax.plot(n, q, color=col, ls=ls, lw=1.0, label=lab)
    # rev4: stress-test variants drawn separately (not part of the physical bands)
    for m, ls in (("SLy4_L76", ":"), ("SLy4_L106", "--")):
        if (RESULTS / f"eos_tab_cold_npemu_{m}.csv").exists():
            n, q = cold(m)
            ax.plot(n, q, color="0.45", ls=ls, lw=0.9,
                    label=r"SLy4$_{L%s}$ (stress test)" % m.split("_L")[1])
    # rev4: Chabanov & Rezzolla PRL (2025) low/medium/high prescriptions, local Q evaluated with the equilibrium
    # modulus M_R of TNTYST, the EoS of their dynamics (results/eos_rev3_tntyst_cold.csv, n = 2 n_sat = 0.30 fm^-3)
    tn = RESULTS / "eos_rev3_tntyst_cold.csv"
    if tn.exists():
        row = [r for r in read_csv(tn) if abs(r["nsat"] - 0.15) < 1e-9 and abs(r["x"] - 2.0) < 1e-9][0]
        qs = [row[f"CR_{c}_Qloc"] for c in ("low", "medium", "high")]
        ax.plot([2.0 * 0.15 / N0] * len(qs), qs, "k^", ms=3.5, label=r"C&R PRL prescriptions ($M_R$ of TNTYST)")
    # the two CompOSE tables of the physical set ($npe$, no muons), thin lines
    for m, ls, lab in (("SFHo_tab", "-.", r"SFHo, HS(DD2) ($npe$, CompOSE)"), ("DD2_tab", "-.", None)):
        if (RESULTS / f"eos_tab_cold_npe_{m}.csv").exists():
            n, q = cold(m)
            ax.plot(n, q, color=C[3], ls=ls, lw=0.7, label=lab)
    # TNTYST npe-mu, the EoS of the C&R dynamics (results/eos_rev5_tntyst_curve.csv,
    # src/via1/eos/rev5_tntyst_curve.py): central estimate and conservative bound
    tc = RESULTS / "eos_rev5_tntyst_curve.csv"
    if tc.exists():
        rows = read_csv(tc)
        x = np.array([r["n_over_n0"] for r in rows])
        ax.plot(x, [r["Qloc_central"] for r in rows], color="k", lw=0.9, label=r"TNTYST ($npe\mu$, central)")
        ax.plot(x, [r["Qloc_bound_all"] for r in rows], color="k", lw=0.6, ls=":", label="TNTYST (conservative bound)")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.text(3.95, 1.25, "$Q=1$", ha="right", va="bottom", fontsize=7)
    ax.set_yscale("log"); ax.set_ylim(0.5, 3e5)
    ax.set_ylabel(r"local $Q_{\min}$ (cold, $\beta$-eq.)")
    # legend above the panel so that it hides no curve
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=2, columnspacing=0.8,
              handlelength=1.6, borderaxespad=0.0)
    # lower panel: hot transparent and trapped envelopes over admissible models
    ax = axs[1]
    for regime, col, lab in (("cold_npemu", "0.45", "cold (physically consistent EoSs)"),
                             ("transparent", C[1], r"transparent, $T$=1-10 MeV (isentropic)"),
                             ("trapped", C[0], r"trapped, $Y_L$=0.1-0.4, $T$=10-50 MeV")):
        pts = {}
        for m, rows in maps.items():
            if not adm.get(m) or m.endswith("_tab") or m in ("SLy4_L76", "SLy4_L106"):
                # exclude npe-only / finite-difference-unreliable tables and (rev4) the two stress tests
                continue
            for r in rows:
                reg = r["regime"]
                okr = (reg.startswith(regime) or (regime == "cold_npemu" and reg == "cold_npe" and m.endswith("_tab")))
                if okr and np.isfinite(r["Qmin"]):
                    pts.setdefault(round(r["n_n0"], 4), []).append(r["Qmin"])
        x = np.array(sorted(pts)); s = (x >= 0.99) & (x <= 4.01); x = x[s]
        lo = np.array([min(pts[k]) for k in x]); hi = np.array([max(pts[k]) for k in x])
        ax.fill_between(x, lo, np.minimum(hi, 1e6), color=col, alpha=0.25, lw=0)
        ax.plot(x, lo, color=col, lw=1.0, label=lab)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(0.5, 1e8)
    ax.set_xlabel(r"$n/n_0$  ($n_0=0.16$ fm$^{-3}$)"); ax.set_ylabel(r"local $Q_{\min}$")
    ax.set_xlim(1.0, 4.0)
    ax.legend(loc="upper left", frameon=False, ncol=1)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "eos_Qmin_local.pdf", bbox_inches="tight")
    fig.savefig(FIG / "eos_Qmin_local.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()


def figure_only():
    """Regenerate figures/eos_Qmin_local.pdf from cached results (no CompOSE tables needed)."""
    maps, valid = load()
    adm = {m: admissible(v)[0] for m, v in valid.items()}
    figure(maps, adm)
