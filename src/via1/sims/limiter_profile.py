"""explicit translation of the Chabanov & Rezzolla (C&R) prescriptions and
the density/temperature profile of the PRD causality cap versus the uncapped zeta/tau and the
microphysical relaxation strength Delta M.  Formulas: paper/proofs/limiter_audit.tex.

Verified from the sources (arXiv HTML, read 2026-11-29):
 PRD (arXiv:2311.13027):
   eq. (30)  c_s'^2 = (zeta/tau_Pi) / (rho h') + (dp/de)_rho + (1/h') (dp/drho)_e ,  h' = h + Pi/rho (eq. 23),
             h = (e+p)/rho, e = total energy density, rho = rest-mass density.
   eq. (31)  if c_s'^2 > c_max^2:  tau_Pi = zeta/(rho h') [c_max^2 - (dp/de)_rho - (1/h')(dp/drho)_e]^{-1}
             "c_max is a free parameter between 0 <= c_max^2 < 1"; NO numerical value stated in PRD.
   Sec. II.3: zeta = zeta_l (rho<=rho_l), cubic in rho (eqs. 48-51, zero slope at both ends) for
             rho_l<rho<rho_h, zeta_h (rho>=rho_h); tau = tau_l, linear, tau_h.  zeta_l = 0,
             tau_h ~ 1.1 dt_min, tau_l ~ 1.1 dt_max.
   Sec. III.3.1 (BNS): hybrid EoS p = p_cold + rho eps_th (Gamma_th - 1), Gamma_th = 1.7, cold part a
             beta-equilibrated slice of TNTYST; zeta_h in {zeta0, zeta0/2, zeta0/5, 0}, zeta0 = 1e30 g/(cm s);
             tau_h ~ 2.7e-4 ms; rho_h ~ 4.52e14 g/cm^3, rho_l ~ 1.13e12 g/cm^3.  tau_l NOT stated.
 PRL (arXiv:2307.10464): "full nonlinear characteristic velocity is set to 0.99" (Bemfica et al. 2019);
   same TNTYST + Gamma_th = 1.7 hybrid; n_sat ~ 0.15 fm^-3; End Matter: zeta/tau = rho^3 (dYe_eq/drho)^2
   (d^2 eps/dYe^2) with eps_e = k_e (Ye - Ye_eq)^2, k_e = 0.6 c^2, Ye_eq linear from Ye_sat = 0.04625 at
   rho_sat to Ye_end at rho_end = 7 rho_sat, Ye_eq = Ye_sat rho/rho_sat below rho_sat.
Assumptions (stated, not from the sources): c_max = 0.99 also in PRD (taken from PRL; c_max = 0.95 given
   for sensitivity); m_b = atomic mass unit for rho <-> n; tau_l/tau_h in {1, 32} (32 = 2^5 = Berger-Oliger
   time refinement between level 1 and the finest "sixth refinement level"; NOT stated in PRD).
TNTYST itself is not available here: the cold slice is replaced by the cold beta-equilibrium npe-mu
   tables of this work (13 admissible EoSs at T = 0; 5 analytic EoSs at T > 0).
Thermal content: e_th(n, T) = rho eps_th = eps_micro(n, T; transparent beta-eq) - e_cold(n)
   (results/sims_audit_microT.csv, src/via1/sims/limiter_micro.py).
Outputs: results/sims_audit_limiter.csv (profiles), results/sims_audit_limiter_summary.json,
         figures/sims_audit_limiter.pdf
"""
from __future__ import annotations

import csv
import json

import numpy as np

from via1.eos.tables import cold_table
from via1.provenance import save_csv, save_json, RESULTS, ROOT

MEV_FM3 = 1.602176634e33          # erg cm^-3 per MeV fm^-3
M_U_G = 1.66053906660e-24         # g  (m_b assumption)
M_U_MEV = 931.49410242            # MeV
NSAT = 0.15
GTH = 1.7
CMAX, CMAX_ALT = 0.99, 0.95
RHO_H, RHO_L = 4.52e14, 1.13e12   # g cm^-3
TAU_H = 2.7e-7                    # s
ZETA0 = 1e30
ZETA_H = (ZETA0 / 5, ZETA0 / 2, ZETA0)
TAUL_RATIOS = (1.0, 32.0)
YE_SAT, KE = 0.04625, 0.6
YE_END = {"low": 7 * YE_SAT, "medium": 0.5, "high": 0.75}
ADMISSIBLE = ["SLy4", "SLy4_L76", "SLy4_L106", "DD2", "FSU2", "NL3", "FSU2wr_0.02", "FSU2wr_0.04",
              "FSU2wr_0.06", "NL3wr_0.03", "NL3wr_0.06", "SFHo_tab", "DD2_tab"]


def n_of_rho(rho):
    return rho / M_U_G * 1e-39          # fm^-3


def zeta_tau_PRD(n, zeta_h, taul_ratio):
    """Uncapped zeta(rho), tau(rho) of PRD Sec. II.3 (eqs. 48-51 cubic; linear tau)."""
    rho = np.asarray(n) * 1e39 * M_U_G
    zl, zh, rl, rh = 0.0, zeta_h, RHO_L, RHO_H
    D = (rh - rl) ** 3
    a = 2 * (zl - zh) / D
    b = 3 * (rl + rh) * (zh - zl) / D
    c = 6 * rh * rl * (zl - zh) / D
    d = ((3 * rh * rl**2 - rl**3) * zh + (rh**3 - 3 * rh**2 * rl) * zl) / D
    zeta = np.where(rho >= rh, zh, np.where(rho <= rl, zl, a * rho**3 + b * rho**2 + c * rho + d))
    tau_l = TAU_H * taul_ratio
    m = (TAU_H - tau_l) / (rh - rl)
    tau = np.where(rho >= rh, TAU_H, np.where(rho <= rl, tau_l, TAU_H - m * (rh - rho)))
    return zeta, tau


def zt_PRL(n, case):
    """zeta/tau = 2 k_e rho^3 (dYe_eq/drho)^2 [MeV fm^-3] (PRL End Matter), rho = m_b n."""
    x = np.asarray(n) / NSAT
    slope = np.where(x < 1, YE_SAT, (YE_END[case] - YE_SAT) / 6.0) * (x <= 7)   # dYe/d(rho/rho_sat)
    return 2 * KE * (np.asarray(n) * M_U_MEV) * x**2 * slope**2


def hybrid(e_c, p_c, MR_c, e_th, cmax=CMAX):
    """Hybrid EoS p = p_c + (G-1) e_th, e = e_c + e_th (energies in MeV fm^-3, e_th = rho eps_th).
    (e+p) c_s^2 = n dp_c/dn + G (G-1) e_th  (derivation in limiter_audit.tex; checked numerically below).
    Returns c_s^2, cap = (e+p)(cmax^2 - c_s^2)  (linear order in Pi, i.e. rho h' -> e+p)."""
    w = e_c + p_c + GTH * e_th
    cs2 = (MR_c + GTH * (GTH - 1) * e_th) / w
    return cs2, w * (cmax**2 - cs2)


def check_cs2_formula():
    """Finite-difference check of eq.(30)'s c_s^2 = (dp/de)_rho + (1/h)(dp/drho)_e for the hybrid EoS
    on an analytic cold polytrope, against the closed form used in hybrid()."""
    K, G = 100.0, 2.0                       # geometric units, cold polytrope p_c = K rho^G
    pc = lambda r: K * r**G
    epsc = lambda r: K * r ** (G - 1) / (G - 1)
    def p_of(rho, e):                       # e total energy density
        eps = e / rho - 1.0
        return pc(rho) + (GTH - 1) * rho * (eps - epsc(rho))
    rho, eth_spec = 1.0e-3, 0.05
    e = rho * (1 + epsc(rho) + eth_spec)
    p = p_of(rho, e); h = (e + p) / rho
    dr, de = rho * 1e-6, e * 1e-6
    dpde = (p_of(rho, e + de) - p_of(rho, e - de)) / (2 * de)
    dpdr = (p_of(rho + dr, e) - p_of(rho - dr, e)) / (2 * dr)
    cs2_fd = dpde + dpdr / h
    MRc = rho * G * K * rho ** (G - 1)
    cs2_cf, _ = hybrid(rho * (1 + epsc(rho)), pc(rho), MRc, rho * eth_spec)
    return dict(cs2_fd=cs2_fd, cs2_closed=float(cs2_cf), rel_err=abs(cs2_fd / cs2_cf - 1))


def read_micro():
    p = RESULTS / "sims_audit_microT.csv"
    rows = list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
    out = {}
    for r in rows:
        out.setdefault(r["model"], []).append({k: (float(v) if k != "model" else v) for k, v in r.items()})
    return {m: {k: np.array([r[k] for r in rs]) for k in rs[0] if k != "model"} for m, rs in out.items()}


def active_ranges(x, mask):
    """List of [x_start, x_end] intervals where mask is True (grid resolution)."""
    out, start = [], None
    for xi, mi in zip(x, mask):
        if mi and start is None:
            start = xi
        if not mi and start is not None:
            out.append([float(start), float(prev)]); start = None
        prev = xi
    if start is not None:
        out.append([float(start), float(x[-1])])
    return out


def run():
    chk = check_cs2_formula()
    print("c_s^2 check", chk)
    x = np.round(np.arange(1.0, 3.0001, 0.02), 3)
    n = x * NSAT
    rows, summary = [], dict(check_cs2=chk, n_h_over_nsat=n_of_rho(RHO_H) / NSAT,
                             n_l_over_nsat=n_of_rho(RHO_L) / NSAT, activity={}, prl={}, cap_ranges={})
    micro = read_micro()
    # --- T = 0, all 13 admissible cold EoSs; T = 10, 30 MeV for the 5 analytic EoSs with thermal data
    cases = [(m, 0.0) for m in ADMISSIBLE] + [(m, T) for m in micro for T in (10.0, 30.0)]
    for m, T in cases:
        if T == 0:
            t = cold_table(m, crust=False)
            g = lambda k: np.interp(n, t["n"], t[k])
            e_c, p_c, MR_c, dM, dM_alt = g("eps"), g("P"), g("M_R"), g("dM"), np.full_like(n, np.nan)
            e_th = np.zeros_like(n)
        else:
            d = micro[m]
            g = lambda k: np.interp(x, d["x"], d[k])
            e_c, p_c, MR_c = g("e_c"), g("p_c"), g("MR_c")
            e_th = g(f"eps_T{int(T)}") - e_c
            dM = g("dM_T10") if T == 10 else g("dM_T30_trap")
            dM_alt = np.full_like(n, np.nan) if T == 10 else g("dM_T30_transp")
        cs2, cap = hybrid(e_c, p_c, MR_c, e_th)
        _, cap95 = hybrid(e_c, p_c, MR_c, e_th, CMAX_ALT)
        rec = dict(model=m, T=T)
        for zh in ZETA_H:
            for tr in TAUL_RATIOS:
                z, tau = zeta_tau_PRD(n, zh, tr)
                zt = z / tau / MEV_FM3
                act = zt > cap
                key = f"{m}|T{T:g}|zeta{zh:.0e}|taul{tr:g}"
                summary["activity"][key] = dict(ranges=active_ranges(x, act),
                                                ratio_at_2nsat=float(np.interp(2.0, x, zt / cap)),
                                                ratio_at_1nsat=float(zt[0] / cap[0]),
                                                ratio_at_3nsat=float(zt[-1] / cap[-1]))
                rec[f"zt_{zh:.0e}_{tr:g}"] = zt
        for c in YE_END:
            ztp = zt_PRL(n, c)
            summary["prl"][f"{m}|T{T:g}|{c}"] = dict(max_ratio_to_cap=float(np.max(ztp / cap)),
                                                    at_2nsat=float(np.interp(2.0, x, ztp)))
        summary["cap_ranges"][f"{m}|T{T:g}"] = dict(cap_1=float(cap[0]), cap_2=float(np.interp(2.0, x, cap)),
                                                     cap_3=float(cap[-1]), cs2_max=float(cs2.max()),
                                                     dM_2=float(np.interp(2.0, x, dM)),
                                                     cap_over_dM_min=float(np.nanmin(cap / np.where(dM > 0, dM, np.nan))))
        for i in range(len(n)):
            row = dict(model=m, T_MeV=T, x=x[i], n=n[i], e_c=e_c[i], p_c=p_c[i], MR_c=MR_c[i], e_th=e_th[i],
                       cs2_hybrid=cs2[i], cap_099=cap[i], cap_095=cap95[i], dM_micro=dM[i],
                       dM_micro_T30_transparent=dM_alt[i])
            for k, v in rec.items():
                if k.startswith("zt_"):
                    row[k] = v[i]
            for c in YE_END:
                row[f"zt_PRL_{c}"] = zt_PRL(n[i], c)
            rows.append(row)
    params = dict(nsat=NSAT, Gamma_th=GTH, cmax=CMAX, cmax_alt=CMAX_ALT, rho_h=RHO_H, rho_l=RHO_L, tau_h=TAU_H,
                  zeta_h=ZETA_H, taul_ratios=TAUL_RATIOS, m_b_g=M_U_G, Ye_sat=YE_SAT, k_e=KE, Ye_end=YE_END)
    save_csv("sims_audit_limiter.csv", rows, __file__, params)
    save_json("sims_audit_limiter_summary.json", summary, __file__, params)
    figure(rows)
    return rows, summary


def figure(rows):
    from via1.eos.analysis_phase3 import _pure_python_fonttools
    _pure_python_fonttools()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in"})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    xh = n_of_rho(RHO_H) / NSAT
    for ax, T in zip(axs, (0.0, 10.0, 30.0)):
        rs = [r for r in rows if r["T_MeV"] == T]
        models = list(dict.fromkeys(r["model"] for r in rs))
        X = np.array(sorted(set(r["x"] for r in rs)))
        def band(key):
            A = np.array([[r[key] for r in rs if r["model"] == m] for m in models])
            return np.nanmin(A, 0), np.nanmax(A, 0)
        lo, hi = band("cap_099")
        ax.fill_between(X, lo, hi, color="C0", alpha=0.35, lw=0, label=r"cap $(e+p)(c_{\max}^2-c_s^2)$")
        lo, hi = band("dM_micro")
        lo = np.maximum(lo, 1e-4)
        ax.fill_between(X, lo, hi, color="C2", alpha=0.45, lw=0,
                        label=r"micro $\Delta M$" + (" (trapped $Y_L$=0.2)" if T == 30 else ""))
        r0 = [r for r in rs if r["model"] == models[0]]
        for zh, ls in zip(ZETA_H, (":", "--", "-")):
            ax.plot(X, [r[f"zt_{zh:.0e}_1"] for r in r0], "k", ls=ls, lw=0.9,
                    label=rf"$\zeta_h/\tau$, $\zeta_h$={zh/1e29:g}e29" if T == 0 else None)
            ax.plot(X, [r[f"zt_{zh:.0e}_32"] for r in r0], "C3", ls=ls, lw=0.7,
                    label=r"same, $\tau_l=32\tau_h$" if (T == 0 and zh == ZETA0) else None)
        for c, col in zip(YE_END, ("C4", "C5", "C1")):
            ax.plot(X, [r[f"zt_PRL_{c}"] for r in r0], color=col, lw=0.7, ls="-.",
                    label=f"PRL {c}" if T == 10 else None)
        # cold TNTYST npe-mu, the EoS of the C&R dynamics (results/eos_rev5_tntyst_curve.csv)
        tc = RESULTS / "eos_rev5_tntyst_curve.csv"
        if T == 0 and tc.exists():
            with open(tc) as fh:
                rr = list(csv.DictReader(l for l in fh if not l.startswith("#")))
            ax.plot([float(r["x"]) for r in rr], [float(r["dM_central"]) for r in rr], color="C8", lw=1.1,
                     label=r"TNTYST $\Delta M$ ($npe\mu$)")
            ax.plot([float(r["x"]) for r in rr], [float(r["dM_bound_all"]) for r in rr], color="C8", lw=0.8, ls=":")
        ax.axvline(xh, color="0.4", lw=0.5)
        ax.set_yscale("log"); ax.set_ylim(1e-2, 5e3); ax.set_xlim(1, 3)
        ax.set_xlabel(r"$n/n_{\rm sat}$"); ax.set_title(f"T = {T:g} MeV", fontsize=8)
    axs[0].set_ylabel(r"$\zeta/\tau$, $\Delta M$ [MeV fm$^{-3}$]")
    # one legend above the panels, outside the data (revision 3: avoid overlap with the bands)
    handles, labels = [], []
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=6, frameon=False,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "sims_audit_limiter.pdf")
    fig.savefig(ROOT / "figures" / "sims_audit_limiter.png", dpi=200)


def figure_from_csv():
    """Regenerate the figure from results/sims_audit_limiter.csv without recomputing."""
    import csv
    from via1.eos.analysis_phase3 import _pure_python_fonttools
    _pure_python_fonttools()
    with open(ROOT / "results" / "sims_audit_limiter.csv") as fh:
        raw = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    rows = []
    for r in raw:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = v
        rows.append(d)
    figure(rows)


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure_from_csv()
        raise SystemExit
    rows, s = run()
    print(json.dumps({k: v for k, v in s.items() if k != "activity"}, indent=1, default=float)[:6000])
