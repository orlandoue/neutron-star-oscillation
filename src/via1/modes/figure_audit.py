"""Figure: full-GR versus relativistic-Cowling l=2 f-mode along the cold
sequences (frequency, compressional fraction, ceiling).  Reads results/modes_audit_fullgr_fmode.csv.
Output: figures/modes_audit_fullgr_vs_cowling.pdf (+ .png)
"""
from __future__ import annotations

import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from via1.provenance import RESULTS, ROOT


def run():
    rows = list(csv.DictReader(l for l in open(RESULTS / "modes_audit_fullgr_fmode.csv") if not l.startswith("#")))
    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(models)))
    for m, c in zip(models, cols):
        rs = [r for r in rows if r["model"] == m]
        M = np.array([float(r["M"]) for r in rs])
        g = lambda k: np.array([float(r[k]) for r in rs])
        ax[0].plot(M, g("f_GR_R"), "-o", ms=3, color=c, label=m)
        ax[0].plot(M, g("f_Cow_R"), "--", color=c)
        ax[1].semilogy(M, g("R_E") * g("Fc_GR"), "-o", ms=3, color=c)   # GR: energy normaliser K_fl/R_E
        ax[1].semilogy(M, g("Fc_Cow"), "--", color=c)
        ax[2].semilogy(M, 1 / (g("R_E") * g("B_GR")), "-o", ms=3, color=c)
        ax[2].semilogy(M, 1 / g("B_Cow"), "--", color=c)
    ax[0].set_ylabel("$f$ [kHz]")
    ax[1].set_ylabel("$F_c$")
    ax[2].set_ylabel(r"$Q_{\min}$ (f-mode estimate)")
    for a in ax:
        a.set_xlabel(r"$M/M_\odot$")
    ax[0].legend(fontsize=6, frameon=False)
    ax[0].set_title("solid: full GR, dashed: Cowling", fontsize=7)
    fig.tight_layout()
    out = ROOT / "figures" / "modes_audit_fullgr_vs_cowling"
    fig.savefig(str(out) + ".pdf")
    fig.savefig(str(out) + ".png", dpi=150)


if __name__ == "__main__":
    run()
