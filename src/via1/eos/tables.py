"""Public API of via1.eos for the modes phase.

    from via1.eos.tables import cold_table, hot_table, trapped_table, MODELS, get_matter
    t = cold_table("SLy4")                 # dict of numpy arrays, MeV fm^-3 / fm^-3
    eos = TabulatedEoS.from_MeVfm3(t["P"], t["eps"], t["M_U"], t["M_R"], P_surf=t["P"][0])

Returned keys (arrays on a common grid, ascending in n, crust first when crust=True):
    n [fm^-3], eps [MeV fm^-3, incl. rest mass], P, M_U, M_R, dM (= M_U - M_R), dM_AB (A^2/|B| check),
    dM_ch0, dM_ch1 (per-channel: electron, muon), Ye, Ymu, Yp, Ynu, T [MeV], sbar [k_B/baryon],
    cU2, cR2, Qmin (local 2 sqrt(M_R M_U)/dM), region (0 crust / 1 core), plus scalars
    glue_eps_jump, model, regime.
Cold tables: T = 0, beta equilibrium (npe mu), Delta M from isentropic(=isothermal at T=0) moduli.
Hot tables (`hot_table`): neutrino-transparent npe mu at fixed entropy per baryon `s` (isentropic
    star) or fixed T; M_U, M_R isentropic.  Trapped (`trapped_table`): npe nu_e at fixed Y_L and fixed s
    or T; equilibrium mu_n + mu_nu = mu_p + mu_e; frozen = fixed (Y_e, Y_nu).
Crust: Read et al. (2009) SLy piecewise polytrope, glued at P_core(n_t = 0.08 fm^-3), Delta M = 0 there
    (see crust.py). For hot/trapped tables the same COLD crust is glued below P_core(n_t) (crude; documented).
Results are cached as CSV with provenance in results/eos_tab_<regime>_<model>[...].csv.
"""
from __future__ import annotations
import os, csv, json
from pathlib import Path
import numpy as np
from .skyrme import Skyrme
from .rmf import NLRMF, DDRMF, family_member
from .matter import Matter
from .crust import glue, N_T
from ..provenance import save_csv, RESULTS

COMPOSE_DIR = os.environ.get("VIA1_COMPOSE_DIR", "")

# name -> (constructor, short description). L values: curvature definition, see results/eos_saturation.csv
MODELS = {
    "SLy4":       (lambda: Skyrme(), "Skyrme SLy4 (L=46)"),
    "SLy4_L76":   (lambda: Skyrme(dL=30.0, name="SLy4_L76"), "SLy4 + seed L-shift dL=30 (J fixed)"),
    "SLy4_L106":  (lambda: Skyrme(dL=60.0, name="SLy4_L106"), "SLy4 + seed L-shift dL=60 (J fixed)"),
    "NL3":        (lambda: NLRMF("NL3"), "NL3 (L=118)"),
    "FSU2":       (lambda: NLRMF("FSU2"), "FSU2 (L=113)"),
    "IUFSU":      (lambda: NLRMF("IUFSU"), "IU-FSU (L=47)"),
    "DD2":        (lambda: DDRMF(), "DD2 density-dependent RMF (L=55)"),
}
for _lv in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06):
    MODELS[f"FSU2wr_{_lv:.2f}"] = ((lambda lv=_lv: family_member("FSU2", lv)),
                                   f"FSU2 with Lambda_v={_lv}, S(kF=1.15) fixed")
    MODELS[f"NL3wr_{_lv:.2f}"] = ((lambda lv=_lv: family_member("NL3", lv)),
                                  f"NL3 with Lambda_v={_lv}, S(kF=1.15) fixed")
TABULATED = ("SFHo_tab", "DD2_tab")


def get_nucleons(name):
    return MODELS[name][0]()


def get_matter(name, regime="npemu", YL=None):
    if name in TABULATED:
        from .compose import CompOSEMatter
        reg = "npe" if regime in ("npe", "npemu") else regime
        return CompOSEMatter(name.split("_")[0].lower(), reg, YL, base=COMPOSE_DIR or None)
    return Matter(get_nucleons(name), regime, YL)


def _rows_to_arrays(rows):
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def _flatten(o, regime):
    Y = np.atleast_1d(o["Y"])
    return dict(n=o["n"], T=o["T"], sbar=o["sbar"], eps=o["eps"], P=o["P"], M_U=o["M_U"], M_R=o["M_R"],
                dM=o["dM"], dM_AB=o["dM_AB"], dM_ch0=o["dM_ch0"], dM_ch1=o.get("dM_ch1", 0.0),
                M_U_T=o["M_U_T"], M_R_T=o["M_R_T"], dM_T=o["dM_T"],
                Ye=float(Y[0]), Ymu=float(o.get("Ymu", 0.0)), Yp=o["Yp"], Ynu=float(o.get("Ynu", 0.0)),
                cU2=o["cU2"], cR2=o["cR2"], Qmin=o["Qmin"])


def _cache_path(tag):
    return RESULTS / f"eos_tab_{tag}.csv"


def _read_cache(tag):
    p = _cache_path(tag)
    if not p.exists():
        return None
    with p.open() as f:
        lines = [l for l in f if not l.startswith("#")]
    r = list(csv.DictReader(lines))
    return {k: np.array([float(x[k]) for x in r]) for k in r[0].keys()}


def _finish(core, crust, model, regime):
    core = {k: np.asarray(v, float) for k, v in core.items()}
    out = glue(core) if crust else dict(core, region=np.ones(len(core["n"]), int))
    out["model"] = model; out["regime"] = regime
    return out


def default_grid(n_max=1.6, npts=64, n_lo=0.025):
    return np.geomspace(n_lo, n_max, npts)


def cold_table(model, n=None, crust=True, muons=True, use_cache=True, script=__file__):
    """Cold (T=0) beta-equilibrium table; see module docstring."""
    regime = "npemu" if (muons and model not in TABULATED) else "npe"   # CompOSE tables: no muons
    tag = f"cold_{regime}_{model}"
    core = _read_cache(tag) if (use_cache and n is None) else None
    if core is None:
        nn = default_grid() if n is None else np.asarray(n)
        m = get_matter(model, regime)
        rows = []
        for x in nn:
            try:
                o = m.moduli(float(x), 0.0)
            except (ValueError, RuntimeError):
                if x < 0.08:        # e.g. SLy4 + linear L-shift has S(n) < 0 at very low n: skip (crust there)
                    continue
                raise
            rows.append(_flatten(o, regime))
        if n is None:
            save_csv(_cache_path(tag).name, rows, script, dict(model=model, regime=regime, T=0))
        core = _rows_to_arrays(rows)
    return _finish(core, crust, model, regime)


def _hot_rows(m, nn, s=None, T=None):
    rows = []
    if T is not None and s is None:
        for o in m.moduli_grid(nn, float(T)):
            rows.append(_flatten(o, m.regime))
        return rows
    from scipy.optimize import brentq
    Tg = None; Y0 = None
    for x in nn:
        x = float(x)
        Teq = None
        if Tg is not None:
            try:
                Teq, Y = m.equilibrium_s(x, float(s), Tg, Y0=Y0)
                if not (0.05 < Teq < 400.0):
                    Teq = None
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                Teq = None
        if Teq is None:      # robust nested solve: brentq in T on s(T) along beta equilibrium
            g = lambda T: float(m.state(x, T, m.equilibrium_T(x, T))["sbar"]) - s
            lo, hi = 0.5, 20.0
            while g(hi) < 0 and hi < 400:
                hi *= 1.5
            while g(lo) > 0 and lo > 0.11:
                lo *= 0.5
            Teq = brentq(g, lo, hi, xtol=1e-10, rtol=1e-11)
            Y = m.equilibrium_T(x, Teq)
        o = m.moduli(x, float(Teq), Y=Y)
        rows.append(_flatten(o, m.regime)); Tg, Y0 = Teq, Y
    return rows


def hot_table(model, s=None, T=None, n=None, crust=True, muons=True, use_cache=True, script=__file__):
    """Neutrino-transparent hot matter at fixed entropy per baryon s (or fixed T)."""
    assert (s is None) != (T is None)
    regime = "npemu" if (muons and model not in TABULATED) else "npe"   # CompOSE tables: no muons
    tag = f"hot_{regime}_{model}_" + (f"s{s:g}" if s is not None else f"T{T:g}")
    core = _read_cache(tag) if (use_cache and n is None) else None
    if core is None:
        nn = default_grid(n_max=1.3, npts=56, n_lo=0.05) if n is None else np.asarray(n)
        rows = _hot_rows(get_matter(model, regime), nn, s, T)
        if n is None:
            save_csv(_cache_path(tag).name, rows, script, dict(model=model, regime=regime, s=s, T=T))
        core = _rows_to_arrays(rows)
    return _finish(core, crust, model, regime)


def trapped_table(model, YL, s=None, T=None, n=None, crust=True, use_cache=True, script=__file__):
    """Neutrino-trapped matter at fixed Y_L (electron flavour) and fixed s (or T)."""
    assert (s is None) != (T is None)
    tag = f"trapped_{model}_YL{YL:g}_" + (f"s{s:g}" if s is not None else f"T{T:g}")
    core = _read_cache(tag) if (use_cache and n is None) else None
    if core is None:
        nn = default_grid(n_max=1.3, npts=56, n_lo=0.05) if n is None else np.asarray(n)
        rows = _hot_rows(get_matter(model, "trapped", YL), nn, s, T)
        if n is None:
            save_csv(_cache_path(tag).name, rows, script, dict(model=model, regime="trapped", YL=YL, s=s, T=T))
        core = _rows_to_arrays(rows)
    return _finish(core, crust, model, "trapped")


def tov_sequence(t, npc=40):
    """Quick TOV sequence on a table (uses via1.modes.core). Returns arrays Pc, nc, M [Msun], R [km], and Mmax."""
    from ..modes.core import TabulatedEoS, tov, MSUN_KM
    ok = (t["M_R"] > 0) & np.isfinite(t["M_R"])
    eos = TabulatedEoS.from_MeVfm3(t["P"][ok], t["eps"][ok], t["M_U"][ok], t["M_R"][ok], P_surf=t["P"][ok][0])
    Pcs = np.geomspace(5.0, t["P"][ok][-1] * 0.98, npc)
    M, R = [], []
    for Pc in Pcs:
        st = tov(eos, Pc * float(eos.P[-1] / t["P"][ok][-1]), npts=400)
        M.append(st.M / MSUN_KM); R.append(st.R)
    M = np.array(M); R = np.array(R)
    nc = np.interp(np.log(Pcs), np.log(t["P"][ok]), t["n"][ok])
    i = int(np.argmax(M))
    return dict(Pc=Pcs, nc=nc, M=M, R=R, Mmax=float(M[i]), nc_max=float(nc[i]), Mmax_at_edge=(i == len(M) - 1))
