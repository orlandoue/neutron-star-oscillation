"""Figure: max over rate prefactor of W/W_lin for many rate laws (PRD single column, 3.4 in).

Reads results/bounds_laws.csv, bounds_stategamma_{A,B,C}.csv, bounds_adversarial.csv.
Output: figures/bounds_ratio_laws.pdf
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.make_figure
"""
from __future__ import annotations

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from via1.provenance import ROOT

C_CONST, C_PHYS, C_NONPHYS = "#2a78d6", "#1baf7a", "#eb6834"   # validated categorical slots 1,3,2


def read(name):
    p = ROOT / "results" / name
    with p.open() as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def main():
    items = []   # (label, value, group)
    laws = read("bounds_laws.csv")
    order = ["linear", "x+x^3", "mUrca suprathermal", "dUrca suprathermal", "exp(x)-1", "1-exp(-x)", "tanh", "sinh",
             "|x|^0 sgn x", "|x|^0.3 sgn x", "|x|^0.5 sgn x", "|x|^2 sgn x", "|x|^3 sgn x", "|x|^4 sgn x", "|x|^5 sgn x",
             "dead zone 0.2", "dead zone 0.4", "x/(1+x^2) (non-monotone)"]
    pretty = {"x+x^3": r"$u+50u^3$", "mUrca suprathermal": "mUrca suprathermal", "dUrca suprathermal": "dUrca suprathermal",
              "exp(x)-1": r"$e^{8u}-1$", "1-exp(-x)": r"$1-e^{-8u}$", "tanh": r"$\tanh(u/0.02)$", "x/(1+x^2) (non-monotone)": r"$u/(1+u^2)$ (non-monot.)"}
    bylaw = {r["law"]: r for r in laws}
    for n in order:
        if n in bylaw:
            lab = pretty.get(n, n.replace("|x|^", "$|u|^{").replace(" sgn x", "}\\,\\mathrm{sgn}\\,u$")
                             if n.startswith("|x|") else n)
            items.append((lab + " [seed scale]", float(bylaw[n]["ratio_seed_scale"]), "const"))
    B = read("bounds_stategamma_B.csv")
    for r in B:
        if abs(float(r["tT"]) - 2 / 3) < 1e-6 and float(r["A_phys"]) in (0.1, 0.3, 0.5):
            items.append((f"{r['rate']} $n^qT^p$, $\\delta n/n={float(r['A_phys']):g}$", float(r["ratio_max"]), "phys"))
    A = read("bounds_stategamma_A.csv")
    for r in A:
        if r["law"] == "linear" and float(r["kappa"]) in (1.0, 3.0):
            items.append((f"$e^{{\\kappa s/A}}u$, $\\kappa={float(r['kappa']):g}$", float(r["ratio_max"]), "phys"))
    try:
        adv = read("bounds_adversarial.csv")
        for cls in ["monotone", "free"]:
            sub = [r for r in adv if r["class"] == cls]
            if sub:
                best = max(sub, key=lambda r: float(r["ratio_N3000"]))
                items.append((f"adversarial, $\\gamma$ {'increasing' if cls == 'monotone' else 'arbitrary'} in $s$ ($|\\kappa|\\leq{float(best['K']):g}$)",
                              float(best["ratio_N3000"]), "phys" if cls == "monotone" else "nonphys"))
    except FileNotFoundError:
        pass
    Cc = read("bounds_stategamma_C.csv")
    for r in Cc:
        if float(r["q"]) in (0.5, 2.0, 8.0):
            items.append((f"symmetric $\\gamma(s)$, max/min$={float(r['max_over_min_gamma']):.3g}$", float(r["ratio_max"]), "nonphys"))

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    n = len(items)
    fig, ax = plt.subplots(figsize=(3.4, 0.16 * n + 0.7))
    y = np.arange(n)[::-1]
    col = {"const": C_CONST, "phys": C_PHYS, "nonphys": C_NONPHYS}
    mk = {"const": "o", "phys": "s", "nonphys": "D"}
    for yi, (lab, v, g) in zip(y, items):
        ax.plot([0, v], [yi, yi], color="#d9d8d2", lw=0.8, zorder=1)
        ax.plot(v, yi, mk[g], color=col[g], ms=4, mec="white", mew=0.6, zorder=3)
    ax.axvline(1.0, color="#52514c", lw=0.7, ls="-")
    ax.axvline(8 / np.pi, color="#52514c", lw=0.7, ls=":")
    ax.text(1.0, n - 0.3, r" $W_{\rm lin}$", fontsize=6, va="bottom", color="#52514c")
    ax.text(8 / np.pi, n - 0.3, r" $8/\pi$", fontsize=6, va="bottom", color="#52514c", ha="right")
    ax.set_yticks(y); ax.set_yticklabels([it[0] for it in items], fontsize=5.6)
    ax.set_xlim(0, 2.65); ax.set_ylim(-0.8, n + 0.4)
    ax.set_xlabel(r"$\max_\gamma W/W_{\rm lin}$,  $W_{\rm lin}=\frac{\pi}{2}\Delta M A^2$")
    for sp_ in ["top", "right"]:
        ax.spines[sp_].set_visible(False)
    h = [plt.Line2D([], [], marker=mk[g], color=col[g], ls="", ms=4, label=l) for g, l in
         [("const", r"constant prefactor $\gamma F(u)$"), ("phys", r"state-dependent, rate increasing with $n,T$"),
          ("nonphys", r"state-dependent, non-monotone in $s$")]]
    ax.legend(handles=h, fontsize=5.5, loc="lower right", frameon=False)
    fig.tight_layout(pad=0.3)
    out = ROOT / "figures" / "bounds_ratio_laws.pdf"
    out.parent.mkdir(exist_ok=True)
    try:  # Windows MAX_PATH workaround for fontTools compiled extensions (PDF font embedding)
        from via1.eos.analysis_phase3 import _pure_python_fonttools
        _pure_python_fonttools()
    except Exception:
        pass
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
