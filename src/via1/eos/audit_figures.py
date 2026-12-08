"""Figures for the micro audit: figures/eos_audit_AH_IUF.pdf (validation vs AHHZ21 Fig. 4) and
figures/eos_audit_shift.pdf (mu_Delta and dM/M_R naive vs shifted).  Reads results/eos_audit_*.csv."""
from __future__ import annotations
import csv
import numpy as np
from ..provenance import RESULTS, ROOT
from .analysis_phase3 import _pure_python_fonttools


def _rows(name):
    rows = list(csv.DictReader(l for l in open(RESULTS / name) if not l.startswith("#")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def main():
    _pure_python_fonttools()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "xtick.direction": "in", "ytick.direction": "in",
                         "pdf.fonttype": 42, "legend.fontsize": 6.5})
    (ROOT / "figures").mkdir(exist_ok=True)
    # validation
    R = [r for r in _rows("eos_audit_AH_IUF.csv") if r["quad"] == "default"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for T, c in ((1.0, "C0"), (3.0, "C2"), (5.0, "C3")):
        rr = sorted((r for r in R if r["T"] == T), key=lambda r: r["n_n0"])
        x = [r["n_n0"] for r in rr]
        ax.plot(x, [r["mu_Delta"] for r in rr], "-", color=c, label=f"this work, T={T:g} MeV")
        ax.errorbar(x, [r["AHHZ_fig4_read"] for r in rr], yerr=0.5, fmt="o", ms=2.5, color=c, mfc="none",
                    elinewidth=0.6, capsize=1.5)
    ax.plot([], [], "ko", mfc="none", ms=2.5, label="AHHZ21 Fig. 4 (read, $\\pm$0.5)")
    ax.set_xlabel("$n_B/n_0$"); ax.set_ylabel(r"$\mu_\Delta$ [MeV]"); ax.set_title("IUF, $npe$, $\\nu$-transparent")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(ROOT / "figures" / "eos_audit_AH_IUF.pdf")
    # shift
    S = _rows("eos_audit_shift.csv")
    models = sorted(set(r["model"] for r in S), key=lambda m: ["DD2", "SLy4", "FSU2", "NL3"].index(m)
                    if m in ["DD2", "SLy4", "FSU2", "NL3"] else 9)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for i, mod in enumerate(models):
        for j, r0 in enumerate((1.0, 2.0, 3.0)):
            rr = sorted((r for r in S if r["model"] == mod and r["n_n0"] == r0), key=lambda r: r["T"])
            T = [r["T"] for r in rr]
            ls = ["-", "--", ":"][j]
            axs[0].plot(T, [r["mu_Delta"] for r in rr], ls, color=f"C{i}", label=f"{mod}, {r0:g}$n_0$")
            axs[1].plot(T, [r["dMMR_shift"] / r["dMMR_naive"] for r in rr], ls, color=f"C{i}")
    axs[0].set_xlabel("T [MeV]"); axs[0].set_ylabel(r"$\mu_\Delta$ [MeV]"); axs[0].legend(frameon=False, ncol=2)
    axs[1].set_xlabel("T [MeV]"); axs[1].set_ylabel(r"$(\Delta M/M_R)_{\rm shift}/(\Delta M/M_R)_{\rm naive}$")
    axs[1].axhline(1, color="0.6", lw=0.5)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "eos_audit_shift.pdf")


if __name__ == "__main__":
    main()
