"""TNTYST npe mu relaxation-strength curve for Figs. 2 and 6.

Same machinery as src/via1/eos/rev4_tntyst_npemu.py (electron-subtracted cold CompOSE table + ideal e, mu; the nine
interpolation variants VARIANTS and FD steps RELS): at x = n/n_sat in {1.0, 1.1, ..., 3.0} (n_sat = 0.15 fm^-3):
  central    = nd3_all, rel = 0.01 (Schur complement)       -> dM_central, Qloc_central = 2 sqrt(M_R M_U)/dM
  bound_all  = max over all variants of max(|dM_schur|, |dM_AB|) -> Qloc_bound (with the central M_R)
  bound_sane = same, variants whose M_R is within 5% of the central one.
    VIA1_TNTYST_DIR=<dir> PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev5_tntyst_curve
Output: results/eos_rev5_tntyst_curve.csv
"""
from __future__ import annotations
import os
import numpy as np
from ..provenance import save_csv

NSAT = 0.15
XS = [round(x, 2) for x in np.arange(1.0, 3.0001, 0.1)]


def qloc(MR, dM):
    return float(2 * np.sqrt(MR * (MR + dM)) / dM) if dM > 0 else float("inf")


def run():
    from .rev4_tntyst_npemu import TNTYSTnpemu, VARIANTS, RELS, one_point
    base = os.environ.get("VIA1_TNTYST_DIR", "")
    raw = []
    for v in VARIANTS:
        kw = {k: val for k, val in v.items() if k != "tag"}
        m = TNTYSTnpemu("npemu", base=base, **kw)
        for x in XS:
            for rel in RELS:
                if v["tag"] != "nd3_all" and rel not in (0.01, 0.05):
                    continue
                try:
                    r = one_point(m, x * NSAT, rel)
                except ValueError as e:
                    print("skip", v["tag"], x, rel, e); continue
                raw.append(dict(variant=v["tag"], x=x, rel=rel, **r))
    rows = []
    for x in XS:
        sel = [r for r in raw if r["x"] == x]
        c = [r for r in sel if r["variant"] == "nd3_all" and r["rel"] == 0.01][0]
        sane = [r for r in sel if abs(r["M_R"] / c["M_R"] - 1) < 0.05]
        b = lambda rs: max(max(abs(r["dM"]), abs(r["dM_AB"])) for r in rs)
        ba, bs = b(sel), b(sane)
        rows.append(dict(x=x, n=x * NSAT, n_over_n0=x * NSAT / 0.16, M_R=c["M_R"], M_U=c["M_U"], Ye=c["Ye"],
                         Ymu=c["Ymu"], dM_central=c["dM"], dM_AB_central=c["dM_AB"], dM_bound_all=ba,
                         dM_bound_sane=bs, dMMR_central=c["dM"] / c["M_R"], dMMR_bound_all=ba / c["M_R"],
                         Qloc_central=qloc(c["M_R"], c["dM"]), Qloc_bound_all=qloc(c["M_R"], ba),
                         Qloc_bound_sane=qloc(c["M_R"], bs), n_variants=len(sel)))
        print({k: (round(v_, 5) if isinstance(v_, float) else v_) for k, v_ in rows[-1].items()}, flush=True)
    save_csv("eos_rev5_tntyst_curve.csv", rows, __file__,
             dict(nsat=NSAT, x=XS, central="nd3_all rel=0.01", bound="max over rev4 VARIANTS of max(|Schur|,|AB|)"))
    return rows


if __name__ == "__main__":
    run()
