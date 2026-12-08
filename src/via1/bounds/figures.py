"""Figure for Phase 2: maximal W/W_lin over rate laws and over rate-prefactor modulations.

figures/bounds_ratios.pdf  (PRD single column).  Data: results/bounds_laws.csv (constant prefactor),
results/bounds_stategamma_A.csv (gamma ~ exp(kappa sin wt): ratio and the proven K_2 bound),
results/bounds_stategamma_B.csv (physical Urca prefactor modulation), results/bounds_stategamma_C.csv
(non-monotone prefactor, approach to the sharp geometric ceiling 8/pi).
"""
from __future__ import annotations

import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from via1.provenance import RESULTS, ROOT
from via1.eos.analysis_phase3 import _pure_python_fonttools

_pure_python_fonttools()
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.6,
                     "legend.fontsize": 6, "legend.frameon": False})


def _read(name):
    with open(RESULTS / name) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def main():
    laws = _read("bounds_laws.csv")
    A = _read("bounds_stategamma_A.csv")
    C = _read("bounds_stategamma_C.csv")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 4.9))
    pretty = {"linear": r"$u$", "x+x^3": r"$u+u^3$", "mUrca suprathermal": "mod. Urca, suprathermal",
              "dUrca suprathermal": "dir. Urca, suprathermal", "exp(x)-1": r"$e^{u}-1$", "1-exp(-x)": r"$1-e^{-u}$",
              "tanh": r"$\tanh u$", "sinh": r"$\sinh u$", "dead zone 0.2": "dead zone 0.2",
              "dead zone 0.4": "dead zone 0.4", "x/(1+x^2) (non-monotone)": r"$u/(1+u^2)$ (non-monotone)"}
    for k in (0, 0.3, 0.5, 1, 2, 3, 4, 5):
        pretty[f"|x|^{k:g} sgn x"] = rf"$|u|^{{{k:g}}}\,{{\rm sgn}}\,u$"
    names = [pretty.get(r["law"], r["law"]) for r in laws]
    a1.barh(range(len(laws)), [float(r["ratio_max"]) for r in laws], color="C0", height=0.6)
    a1.axvline(1, color="k", lw=0.6)
    a1.set_yticks(range(len(laws)))
    a1.set_yticklabels(names, fontsize=5.5)
    a1.set_xlim(0.75, 1.05)
    a1.set_xlabel(r"$\max_\gamma W/W_{\rm lin}$ (constant prefactor)")
    for law, c in (("exp(x)-1", "C3"), ("mUrca suprathermal", "C2"), ("linear", "C0")):
        rs = sorted([r for r in A if r["law"] == law], key=lambda r: float(r["kappa"]))
        k = [float(r["kappa"]) for r in rs]
        a2.plot(k, [float(r["ratio_max"]) for r in rs], "o-", ms=2.5, color=c, label=pretty.get(law, law))
    rs = sorted(A, key=lambda r: float(r["kappa"]))
    ks = sorted(set(float(r["kappa"]) for r in rs))
    K2 = [next(float(r["K2_sphere_bound"]) for r in rs if float(r["kappa"]) == k) for k in ks]
    a2.plot(ks, K2, "k--", lw=0.8, label=r"$K_2$ (Thm. B$'$)")
    a2.axhline(8 / np.pi, color="gray", ls=":", lw=0.8, label=r"$8/\pi$ (any rate)")
    a2.axhline(1, color="k", lw=0.5)
    a2.set_xlabel(r"prefactor modulation $\kappa$, $\gamma\propto e^{\kappa\sin\omega t}$")
    a2.set_ylabel(r"$\max W/W_{\rm lin}$")
    a2.set_ylim(0, 2.7)
    # revision 3: legend below the axes, outside the data
    a2.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.45, -0.28), fontsize=6, columnspacing=1.0)
    cmax = max(float(r["ratio_max"]) for r in C)
    a2.text(0.02, 0.05, f"non-monotone prefactor: up to {cmax:.2f}", transform=a2.transAxes, fontsize=6)
    fig.tight_layout()
    out = ROOT / "figures" / "bounds_ratios.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
