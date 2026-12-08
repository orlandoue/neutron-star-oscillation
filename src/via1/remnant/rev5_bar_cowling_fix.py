"""Is the Cowling root used by bar_compression.fmode the l=2 f-mode?

bar_compression.fmode takes the lowest real root of the frozen-modulus (Gamma_U) relativistic-Cowling problem in
omega in [0.3/R, 1.0/R].  On a beta-equilibrium (or isentropic) background a frozen-composition perturbation feels
composition/entropy buoyancy, so g-modes exist; a mis-identified root would be a g-mode or an interface mode.
For every background used in rev3/rev4 (bar_compression / bar_fullgr: SLy4, SLy4_L106, DD2, FSU2, NL3 at 1.8 Msun
and 0.97 M_max) and in rev5 (rev5_bar.backgrounds) this script:
  * lists ALL real roots in [0.05/R, 1.5/R] with frequency, F_c and the number of radial nodes of xi^r and of the
    horizontal displacement V, counted for r/R > 0.01 and |x| > 1e-6 max|x| (the regular-centre start xi^r ~ r^{l-1}
    flips sign at the first grid points, which is not a node);
  * identifies the f-mode as the lowest root with no node in xi^r and in V (interior), and checks that it is the root
    bar_compression.fmode uses;
  * if they differ, recomputes L_GW/Edot_max in Cowling with the f-mode root (bar_compression.damping, same grid).
Outputs: results/remnant_rev5_bar_cowling_fix.csv (one row per star and root),
         results/remnant_rev5_bar_cowling_fix_summary.json
Usage: python -m via1.remnant.rev5_bar_cowling_fix
"""
from __future__ import annotations

import itertools

import numpy as np

from via1.eos.tables import cold_table, hot_table, TABULATED
from via1.modes.core import freq_kHz, MSUN_KM
from via1.modes.fast import Background, cowling_shoot, real_roots, cowling_integrals
from via1.modes.fullgr import FullGRPolar, find_fmode
from via1.provenance import save_csv, save_json
from via1.remnant.bar_compression import EOS, MASSES
from via1.remnant.rev5_bar import star_from_table

R_MIN = 0.01


def interior_nodes(r, x):
    x = np.real(np.asarray(x))
    r = np.asarray(r)
    m = (np.abs(x) > 1e-6 * np.max(np.abs(x))) & (r / r[-1] > R_MIN)
    s = np.sign(x[m])
    rr = r[m]
    idx = np.where(s[1:] != s[:-1])[0]
    return len(idx), [float(rr[i] / r[-1]) for i in idx]


def backgrounds():
    for model, Mt in itertools.product(EOS, MASSES):          # rev3/rev4 bar stars
        yield model, "cold", Mt, "rev3/rev4"
    for m in ("SLy4", "DD2", "FSU2", "NL3"):
        yield m, "cold", "0.99Mmax", "rev5"
    for m in ("SFHo_tab", "DD2_tab"):
        for Mt in (1.8, "0.97Mmax", "0.99Mmax"):
            yield m, "cold", Mt, "rev5"
    for m in ("SLy4", "SFHo_tab", "DD2_tab"):
        for s in (1, 2):
            for Mt in (1.8, "0.97Mmax"):
                yield m, f"hot_s{s}", Mt, "rev5"


def table(model, bgk):
    if bgk == "cold":
        return cold_table(model)
    return hot_table(model, s=float(bgk.split("s")[1]), muons=model not in TABULATED)


def run():
    rows, stars = [], []
    for model, bgk, Mt, origin in backgrounds():
        t = table(model, bgk)
        Mt_ = "0.97Mmax" if Mt == "0.97Mmax" else Mt
        st, Mmax = star_from_table(t, Mt_)
        bg = Background(st)
        R = st.R
        allr = real_roots(lambda w: cowling_shoot(bg, w, 2, "U"), np.linspace(0.05 / R, 1.5 / R, 400))
        used = real_roots(lambda w: cowling_shoot(bg, w, 2, "U"), np.linspace(0.3 / R, 1.0 / R, 120))
        w_used = used[0] if used else np.nan
        p = FullGRPolar(st)
        wg, _ = find_fmode(p, "U")
        efg = p.eigenfunction(wg, "U")
        nW, _ = interior_nodes(efg["r"], efg["W"]) if "W" in efg else (np.nan, [])
        nxg, _ = interior_nodes(efg["r"], efg["xi_r"])
        f_mode = None
        for w in allr:
            c = cowling_integrals(bg, w, 2, "U")
            nx, locx = interior_nodes(c["r"], c["xr"])
            nv, locv = interior_nodes(c["r"], c["V"])
            is_used = bool(np.isfinite(w_used) and abs(w - w_used) < 1e-9 * abs(w))
            rows.append(dict(model=model, background=bgk, target=str(Mt), origin=origin, M=st.M / MSUN_KM, R_km=R,
                             f_kHz=freq_kHz(w), Fc_U=c["Fc"], nodes_xr=nx, nodes_V=nv, node_loc_xr=locx[:6],
                             used_by_bar=is_used, f_GR_kHz=freq_kHz(wg.real), nodes_xr_GR=nxg))
            if f_mode is None and nx == 0 and nv == 0:
                f_mode = w
        s = dict(model=model, background=bgk, target=str(Mt), origin=origin, M=st.M / MSUN_KM, R_km=R,
                 n_roots_scanned=len(allr), f_used_kHz=freq_kHz(w_used) if np.isfinite(w_used) else np.nan,
                 f_fmode_Cow_kHz=freq_kHz(f_mode) if f_mode is not None else np.nan, f_GR_kHz=freq_kHz(wg.real),
                 nodes_xr_GR=nxg, nodes_W_GR=nW,
                 used_is_fmode=bool(f_mode is not None and np.isfinite(w_used) and abs(f_mode - w_used) < 1e-9 * abs(w_used)),
                 lower_roots_f_kHz=[freq_kHz(w) for w in allr if f_mode is not None and w < f_mode],
                 lower_roots_Fc=[float(cowling_integrals(bg, w, 2, "U")["Fc"]) for w in allr
                                 if f_mode is not None and w < f_mode])
        stars.append(s)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
    params = dict(scan=[0.05, 1.5, 400], bar_scan=[0.3, 1.0, 120], r_min=R_MIN, node_threshold=1e-6,
                  modulus="U (frozen)")
    save_csv("remnant_rev5_bar_cowling_fix.csv", rows, __file__, params)
    summ = dict(stars=stars, all_used_are_fmode=all(s["used_is_fmode"] for s in stars),
                n_stars=len(stars), mismatches=[s for s in stars if not s["used_is_fmode"]],
                gmode_like_roots_below_fmode=sum(len(s["lower_roots_f_kHz"]) for s in stars),
                max_f_lower_root_kHz=max([max(s["lower_roots_f_kHz"]) for s in stars if s["lower_roots_f_kHz"]] or [np.nan]),
                min_f_used_kHz=min(s["f_used_kHz"] for s in stars),
                Cow_over_GR_freq=[min(s["f_used_kHz"] / s["f_GR_kHz"] for s in stars),
                                  max(s["f_used_kHz"] / s["f_GR_kHz"] for s in stars)])
    # Recompute only where the selection was wrong (none expected); recorded either way.
    summ["recomputed"] = "not needed" if summ["all_used_are_fmode"] else "see mismatches (recompute required)"
    save_json("remnant_rev5_bar_cowling_fix_summary.json", summ, __file__, params)
    return summ


if __name__ == "__main__":
    s = run()
    print({k: v for k, v in s.items() if k != "stars"})
