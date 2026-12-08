"""Figures for Phase 4 (PRD single-column width 3.4 in, vector PDF).

fig 1  figures/modes_Qmin_vs_mass.pdf : mode-level Q_min vs gravitational mass for each admissible EoS
       (radial F, first-order bound with equilibrium eigenfunction; l=2 Cowling f-mode).
fig 2  figures/modes_dissipative_test.pdf : measured Q^-1(omega tau) from the dissipative eigenproblem
       vs the bounds (radial mode, Gamma=2 polytrope, dM/MR = 0.05 and 0.3).
"""
from __future__ import annotations

import csv
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from via1.provenance import RESULTS, ROOT
from via1.eos.analysis_phase3 import _pure_python_fonttools

_pure_python_fonttools()

FIG = ROOT / "figures"
EXCLUDED = {"IUFSU"}          # M_max < 2.0 Msun (Phase 3)
STRESS = {"SLy4_L106": ("--", r"SLy4$_{L106}$ (stress test)"), "SLy4_L76": ("-.", r"SLy4$_{L76}$ (stress test)")}
LABELS = {"SFHo_tab": "SFHo", "DD2_tab": "HS(DD2)"}
PALETTE = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C8", "C9"]   # no grey (reserved for stress tests)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "lines.linewidth": 1.0, "legend.fontsize": 6.5, "legend.frameon": False})


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def fig_qmin_vs_mass():
    rows = _read(RESULTS / "modes_eos_sequences.csv")
    fR = {(r["model"], round(_f(r["nc_fm3"]), 6)): r for r in _read(RESULTS / "modes_eos_fmode_R.csv")}
    models = [m for m in dict.fromkeys(r["model"] for r in rows) if m not in EXCLUDED]
    fp = RESULTS / "fullgr_rev4_modes.csv"
    fullgr = _read(fp) if fp.exists() else []
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.2), sharex=True)
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(models):
        rs = [r for r in rows if r["model"] == m]
        M = np.array([_f(r["M"]) for r in rs])
        imax = int(np.nanargmax(M))
        rs, M = rs[: imax + 1], M[: imax + 1]          # stable branch only
        sel = M >= 1.2                                  # window used in the text
        QF = 1 / np.array([_f(r.get("BF_R")) for r in rs])          # radial, equilibrium eigenfunction
        Qr = 1 / np.array([_f(r.get("Brig")) for r in rs])          # eigenfunction-free bound
        Qf = np.array([_f(fR.get((m, round(_f(r["nc_fm3"]), 6)), {}).get("Qf_R")) for r in rs])  # f-mode, equilibrium ef.
        if m in STRESS:                                 # rev4: stress tests visually distinct (grey, no markers)
            c, ls, mk, lab = "0.45", STRESS[m][0], "", STRESS[m][1]
        else:
            c, ls, mk, lab = PALETTE[i % len(PALETTE)], "-", "o", LABELS.get(m, m)
        axs[0].semilogy(M[sel], QF[sel], ls=ls, marker=mk, ms=2, color=c, label=lab)
        axs[0].semilogy(M[sel], Qr[sel], ":", lw=0.8, color=c)
        axs[1].semilogy(M[sel], Qf[sel], ls=ls, marker=mk, ms=2, color=c, lw=0.6, alpha=0.6)
        # full-GR f-mode survey estimate with the GR energy normaliser (results/fullgr_rev4_modes.csv,
        # Q = 1/B_GR_eff as in run_rev4_fullgr_table.py; glued crust; 1.4 Msun <= M <= 0.99 Mmax), large open symbols joined by a line
        g = sorted([r for r in fullgr if r["model"] == m and r["crust"] == "glued"], key=lambda r: _f(r["M"]))
        if g:
            axs[1].semilogy([_f(r["M"]) for r in g], [1 / _f(r["B_GR_eff"]) for r in g], ls=ls, lw=1.1,
                            marker="s" if m not in STRESS else "D", ms=3.2, mfc="none", color=c)
    for ax in axs:
        ax.axhline(1, color="k", lw=0.5, ls=":")
    axs[1].plot([], [], "-", color="k", lw=0.6, alpha=0.6, marker="o", ms=2, label="rel. Cowling")
    axs[1].plot([], [], "-", color="k", lw=1.1, marker="s", ms=3.2, mfc="none", label="full GR")
    axs[1].legend(loc="lower right", fontsize=5.5)
    axs[0].set_ylabel(r"$Q_{\min}$ radial F")
    axs[1].set_ylabel(r"$Q_{\min}$ $l=2$ f")
    axs[1].set_xlabel(r"$M\;[M_\odot]$")
    axs[0].set_ylim(top=3e4)
    axs[0].legend(ncol=2, loc="upper center", fontsize=5.0)
    fig.tight_layout()
    out = FIG / "modes_Qmin_vs_mass.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    return out


def fig_dissipative():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for f, c in ((0.05, "C0"), (0.3, "C3")):
        p = RESULTS / f"modes_dissipative_test_radial_f{f}.csv"
        rows = _read(p)
        for ch, ls in (("1ch", "-"), ("2ch_ratio30", "--")):
            rs = [r for r in rows if r["channels"] == ch]
            wt = np.array([_f(r["omega_tau"]) for r in rs])
            q = np.array([_f(r["Qinv"]) for r in rs])
            ax.loglog(wt, q, ls, color=c, label=fr"$\Delta M/M_R={f}$, {ch[:3]}")
        r0 = rows[0]
        # reference lines in the colour of their curves, labelled in the legend
        ax.axhline(_f(r0["B_R"]), color=c, lw=0.8, ls=":")
        ax.axhline(_f(r0["B_rig"]), color=c, lw=0.8, ls="-.")
        ax.text(0.021, _f(r0["B_rig"]) * 1.08, fr"$\Delta M/M_R={f}$", color=c, fontsize=5.5, va="bottom")
    ax.plot([], [], ":", color="k", lw=0.8, label="survey estimate (equil. eigenfunction)")
    ax.plot([], [], "-.", color="k", lw=0.8, label="eigenfunction-free bound")
    ax.set_xlabel(r"$\omega\tau$")
    ax.set_ylabel(r"$Q^{-1}$ (radial F)")
    ax.legend(loc="lower center", fontsize=5.5)
    fig.tight_layout()
    out = FIG / "modes_dissipative_test.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    return out


if __name__ == "__main__":
    print(fig_qmin_vs_mass())
    print(fig_dissipative())
