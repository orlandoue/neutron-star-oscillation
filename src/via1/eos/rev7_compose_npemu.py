"""muons for the two CompOSE tables SFHo and HS(DD2).

    VIA1_COMPOSE_DIR=<dir> PYTHONPATH=src python -m via1.eos.rev7_compose_npemu [checks|maps|shift|all] [--analyse-only]
        (shift part checkpointed and parallel; VIA1_NPROC, default 10)

WHY. The tables "SFH(SFHo) (with electrons)" and "HS(DD2) (with electrons)" contain n, p, nuclei, e+-, photons and
NO muons (compose.py). Until rev6 the paper quoted them in npe, so they were not comparable with the nine analytic
EoSs (npe mu), for which muons raise Delta M by factors 1.04-15 (Sec. IV).

METHOD (same construction as rev4_tntyst_npemu.py for TNTYST, here at finite T):
  STEP 1 -- hadronic table.  CompOSE: mu_n = mu_b, mu_p = mu_b + mu_q, mu_e = mu_l - mu_q (compose.py).  At every
    table node (T, n_B, Y_q) the electron-positron gas is the ideal relativistic gas at (mu_e, T) (fermi.rfg, g = 2,
    with antiparticles) and the photon gas is pi^2 T^4/45 (matter.photons).  Subtracting both from (P, e, s) gives the
    hadronic (nucleons + nuclei) part P_h, e_h, s_h(T, n_B, Y_p = Y_q); mu_n, mu_p are unchanged.  CHECK (V1): the
    net electron density of the ideal gas at the tabulated mu_e must equal Y_q n_B (charge neutrality of the table):
    reported as max relative mismatch on the uniform-matter nodes used.
  STEP 2 -- npe mu matter.  The hadronic table is a `nuc` object for via1.eos.matter.Matter (regime 'npemu', photons
    on): ideal e+- and mu+- at Y_e, Y_mu with Y_p = Y_e + Y_mu, beta equilibrium mu_n - mu_p = mu_e = mu_mu.
    Interpolation: cubic tensor B-spline in (ln T, ln n_B, Y_q) of the NODE values of the hadronic quantities (as
    compose.py does for the full table); derivatives: 4th-order FD Jacobian of the interpolant, rel = 0.03 (as in
    CompOSEMatter.moduli; ~1/2 grid spacing); rel = 0.015 reported as a check.
  CHECKS: (V2) regime 'npe' of the same construction (electrons removed and put back) reproduces CompOSEMatter npe
    (Delta M, M_R) at n0, 2n0, 3n0, T in T_LIST; (V3) HS(DD2) npe mu vs the analytic DD2 RMF npe mu (same nucleon
    model; rev6 found m*, U agreeing to < 1e-2 MeV).
  MAPS: Delta M/M_R and Q_loc = 2 sqrt(M_R M_U)/Delta M in npe and npe mu at n/n0 = 1..3 (step 0.25), cold
    (T = 0.2 MeV: the FD stencil of the lowest table node 0.1 MeV would be clipped) and transparent T = 1, 3, 5, 10 MeV (isentropic moduli, Matter._post).
  SHIFT: finite-T steady state with separate e and mu Urca balances (urca.mu_delta_npemu), nucleon rate inputs
    m*_N, mu_N from the table (eos.micro, as rev6_shift_compose), leptons ideal; M_R^shift with both constraint rows
    (s/n, dmu_l - mu_Delta^l), stencil h = 0.04 as in audit_shift.analyse_mu, FD Jacobian of the table.
Outputs: results/eos_rev7_compose_npemu_checks.csv, results/eos_rev7_compose_npemu_maps.csv,
  results/eos_rev7_compose_npemu_shift_points.jsonl (checkpoint), results/eos_rev7_compose_npemu_shift.csv,
  results/eos_rev7_compose_npemu_summary.json
"""
from __future__ import annotations
import os, sys, json, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy import ndimage
from scipy.optimize import brentq

from .compose import CompOSEMatter, load_table, _BSpline3
from .matter import Matter, photons
from .fermi import rfg, rfg_mu_from_n
from .constants import ME, MMU
from . import audit_shift as A
from ..provenance import RESULTS, save_csv, save_json

MODELS = {"SFHo_tab": "sfho", "DD2_tab": "dd2"}
N0 = A.N0
N_LIST = A.N_LIST
T_LIST = A.T_LIST
H = A.H
REL_J = 0.03
MAP_X = tuple(np.round(np.arange(1.0, 3.0001, 0.25), 2))
T_COLD = 0.2                        # 'cold': lowest T whose FD stencil (rel 0.03) stays inside the table (node 0.1)
MAP_T = (T_COLD,) + tuple(T_LIST)
Y_LO, Y_HI = 0.0105, 0.595          # table Y_q range [0.01, 0.6]


def _base():
    from .rev6_shift_compose import _base as b
    return b()


class HadronicTable:
    """CompOSE table minus ideal e+- and photons -> nucleons(nn, np, T) for via1.eos.matter.Matter."""

    relativistic = False

    def __init__(self, name, base=None, nb_range=(0.05, 1.3), T_range=(0.1, 20.0)):
        base = base or _base()
        t = load_table(name, base)
        self.name = f"{name.upper()}(CompOSE)-hadrons"
        self.mn = float(t["mn"])
        iT = np.where((t["T"] >= T_range[0] * 0.7) & (t["T"] <= T_range[1] * 1.5))[0]
        iN = np.where((t["nb"] >= nb_range[0] * 0.6) & (t["nb"] <= nb_range[1] * 1.5))[0]
        sl = np.ix_(iT, iN, np.arange(len(t["yq"])))
        self.grid = (np.log(t["T"][iT]), np.log(t["nb"][iN]), t["yq"])
        self._g0 = np.array([g[0] for g in self.grid]); self._dg = np.array([g[1] - g[0] for g in self.grid])
        self._shape = np.array([len(g) for g in self.grid])
        self.Tmin = float(t["T"][iT].min())
        nb3 = t["nb"][iN][None, :, None]
        yq3 = t["yq"][None, None, :]
        mub = (t["mub"][sl] + 1) * self.mn
        muq = t["muq"][sl] * self.mn
        mue = t["mul"][sl] * self.mn - muq
        P = t["p_nb"][sl] * nb3
        s = t["s_nb"][sl] * nb3
        eps = (t["e"][sl] + 1) * self.mn * nb3
        Ph = np.empty_like(P); eh = np.empty_like(P); sh = np.empty_like(P); mism = np.empty_like(P)
        for a, Ti in enumerate(t["T"][iT]):                       # chunk over T (memory of the quadrature)
            el = rfg(mue[a], ME, np.full_like(mue[a], Ti))
            ph = photons(Ti)
            Ph[a] = P[a] - el["P"] - ph["P"]
            eh[a] = eps[a] - el["eps"] - ph["eps"]
            sh[a] = s[a] - el["s"] - ph["s"]
            mism[a] = el["n"] / (yq3[0] * nb3[0]) - 1.0
        self.electron_mismatch = mism                                 # V1 (all nodes; summarised on uniform ones)
        self.nb_nodes = t["nb"][iN]; self.T_nodes = t["T"][iT]; self.yq_nodes = t["yq"]
        mk = lambda arr: _BSpline3(ndimage.spline_filter(np.ascontiguousarray(arr), order=3, mode="mirror"), self)
        self._P = mk(Ph); self._e = mk(eh); self._s = mk(sh); self._mun = mk(mub); self._mup = mk(mub + muq)

    def nucleons(self, nn, np_, T):
        nn, np_, T = np.broadcast_arrays(np.asarray(nn, float), np.asarray(np_, float), np.asarray(T, float))
        n = nn + np_
        Y = np_ / n
        T = np.maximum(T, self.Tmin)
        pts = np.stack([np.log(T), np.log(n), Y], axis=-1)
        return dict(P=self._P(pts), eps=self._e(pts), s=self._s(pts), mu_n=self._mun(pts), mu_p=self._mup(pts))


class CompOSELeptons(Matter):
    """Hadronic CompOSE table + ideal e (+ mu for regime 'npemu') + photons."""

    Y_bracket = (Y_LO, Y_HI)

    def __init__(self, name, regime="npemu", base=None, with_micro=False):
        assert regime in ("npe", "npemu")
        nuc = HadronicTable(name, base)
        super().__init__(nuc, regime, None, photons=True, jac="fd")
        self.table_name = name
        self.Tmin = nuc.Tmin
        self._micro = None
        if with_micro:
            from .rev6_shift_compose import CompOSEUrcaMatter
            self._micro = CompOSEUrcaMatter(name, base=base or _base(), nb_range=(0.05, 1.3), T_range=(0.1, 20.0))

    def state(self, n, T, Y):
        T = np.maximum(np.asarray(T, float), self.Tmin)            # table: lowest node = "cold"
        return super().state(n, T, Y)

    def equilibrium_T(self, n, T, Y0=None):
        n = float(n); T = max(float(T), self.Tmin)
        if self.regime == "npe":
            f = lambda y: float(self.state(n, T, np.array([y]))["dmu"][0])
            return np.array([brentq(f, Y_LO, Y_HI, xtol=1e-14)])

        def F(Yp):
            ym = self._lepton_split(n, T, Yp)
            return float(self.state(n, T, np.array([Yp - ym, ym]))["dmu"][0]), ym
        Yp = brentq(lambda y: F(y)[0], Y_LO, Y_HI, xtol=1e-15, rtol=1e-13)
        ym = F(Yp)[1]
        return np.array([Yp - ym, ym])

    def moduli(self, n, T, Y=None, rel=REL_J, channels=None):
        return super().moduli(n, max(float(T), self.Tmin), Y, rel=rel, channels=channels)

    def urca_disps(self, n, T, Y):
        """Rate inputs: nucleons from the table (eos.micro Dirac masses, table mu_N at Y_q = Y_p), leptons ideal."""
        from .urca import Disp, lepton_disp
        Y = np.atleast_1d(Y)
        Ye = float(Y[0]); Ymu = float(Y[1]) if self.regime == "npemu" else 0.0
        Yp = Ye + Ymu
        mi = self._micro.micro(n, T, Yp)
        st = self.nuc.nucleons(np.array(n * (1 - Yp)), np.array(n * Yp), np.array(max(float(T), self.Tmin)))
        out = []
        for nq, ms, mu in ((n * (1 - Yp), mi["ms_n"], float(st["mu_n"])), (n * Yp, mi["ms_p"], float(st["mu_p"]))):
            nu = float(rfg_mu_from_n(nq, ms, T))
            out.append(Disp("rel", ms, mu - nu, mu, nq))
        out.append(lepton_disp(n * Ye, ME, T))
        if self.regime == "npemu":
            out.append(lepton_disp(n * Ymu, MMU, T))
        return out


_M = {}


def get(model, regime="npemu", with_micro=False):
    key = (model, regime, with_micro)
    if key not in _M:
        _M[key] = CompOSELeptons(MODELS[model], regime, with_micro=with_micro)
    return _M[key]


def qloc(MR, MU, dM):
    return 2 * np.sqrt(MR * MU) / dM if dM > 0 else np.inf


# ------------------------------------------------------------------ checks
def checks():
    from .tables import get_matter
    rows, summ = [], {}
    for mod, name in MODELS.items():
        mu_ = get(mod, "npemu"); npe = get(mod, "npe")
        ref = CompOSEMatter(name, "npe", base=_base())
        nuc = mu_.nuc
        # V1: electron content of the table on uniform-matter nodes n >= 0.1 fm^-3, T <= 30 MeV, 0.01 <= Y_q <= 0.3
        iN = nuc.nb_nodes >= 0.1; iT = nuc.T_nodes <= 30.0; iY = nuc.yq_nodes <= 0.3
        mm = nuc.electron_mismatch[np.ix_(iT, iN, iY)]
        summ[f"{mod}|V1_electron_density_mismatch"] = dict(max_abs=float(np.nanmax(np.abs(mm))),
                                                           median=float(np.nanmedian(mm)))
        for r in N_LIST:
            for T in MAP_T:
                n = N0 * r
                a = npe.moduli(n, T); b = ref.moduli(n, T)
                c = mu_.moduli(n, T); c2 = mu_.moduli(n, T, rel=REL_J / 2)
                row = dict(model=mod, n_n0=r, T=T,
                           dM_npe_roundtrip=a["dM"], dM_npe_compose=b["dM"], MR_npe_roundtrip=a["M_R"],
                           MR_npe_compose=b["M_R"], rel_dM_V2=a["dM"] / b["dM"] - 1, rel_MR_V2=a["M_R"] / b["M_R"] - 1,
                           Ye_npe_roundtrip=float(a["Y"][0]), Ye_npe_compose=float(b["Y"][0]),
                           dMMR_npemu=c["dM"] / c["M_R"], dMMR_npemu_relhalf=c2["dM"] / c2["M_R"],
                           Ymu_npemu=float(c["Y"][1]))
                row.update(dMMR_DD2rmf_npemu=np.nan, rel_V3=np.nan)      # V3 only for HS(DD2)
                if mod == "DD2_tab":                                     # V3: analytic DD2 RMF, same regime
                    dd = get_matter("DD2", "npemu")
                    d = dd.moduli(n, T) if T > T_COLD else dd.moduli(n, 0.0)
                    row.update(dMMR_DD2rmf_npemu=d["dM"] / d["M_R"], rel_V3=(c["dM"] / c["M_R"]) / (d["dM"] / d["M_R"]) - 1)
                rows.append(row)
                print(mod, r, T, "V2 %.2e %.2e" % (row["rel_dM_V2"], row["rel_MR_V2"]),
                      "npemu %.4g" % row["dMMR_npemu"], flush=True)
    for mod in MODELS:
        rs = [r for r in rows if r["model"] == mod]
        summ[f"{mod}|V2_max_abs_rel_dM"] = float(max(abs(r["rel_dM_V2"]) for r in rs))
        summ[f"{mod}|V2_max_abs_rel_MR"] = float(max(abs(r["rel_MR_V2"]) for r in rs))
        summ[f"{mod}|relJ_half_max_abs_rel"] = float(max(abs(r["dMMR_npemu_relhalf"] / r["dMMR_npemu"] - 1) for r in rs))
        if mod == "DD2_tab":
            summ["DD2_tab|V3_vs_DD2rmf_rel"] = [float(min(r["rel_V3"] for r in rs)), float(max(r["rel_V3"] for r in rs))]
    save_csv("eos_rev7_compose_npemu_checks.csv", rows, __file__, dict(N_LIST=N_LIST, T=list(MAP_T),
                                                                      rel=REL_J))
    return rows, summ


# ------------------------------------------------------------------ maps (no shift)
def maps():
    rows = []
    for mod in MODELS:
        for reg in ("npe", "npemu"):
            m = get(mod, reg)
            for T in MAP_T:
                for x in MAP_X:
                    n = N0 * x
                    o = m.moduli(n, T)
                    rows.append(dict(model=mod, regime=reg, T=T, n_n0=x, M_U=o["M_U"], M_R=o["M_R"], dM=o["dM"],
                                     dM_AB=o["dM_AB"], dMMR=o["dM"] / o["M_R"], Qloc=qloc(o["M_R"], o["M_U"], o["dM"]),
                                     Ye=float(o["Y"][0]), Ymu=float(o.get("Ymu", 0.0)),
                                     dM_ch0=o["dM_ch0"], dM_ch1=o.get("dM_ch1", 0.0)))
            print(mod, reg, "done", flush=True)
    save_csv("eos_rev7_compose_npemu_maps.csv", rows, __file__, dict(MAP_X=list(MAP_X), MAP_T=list(MAP_T), n0=N0,
                                                                    rel=REL_J))
    return rows


# ------------------------------------------------------------------ finite-T shift (npe mu)
def _ckpt():
    return RESULTS / "eos_rev7_compose_npemu_shift_points.jsonl"


def _job(args):
    warnings.filterwarnings("ignore")
    model, n, T = args
    from .urca import mu_delta_npemu
    m = get(model, "npemu", with_micro=True)
    t0 = time.time()
    d, info = mu_delta_npemu(m, n, T, return_info=True)
    row = dict(key=A._key(model, n, T), model=model, n=n, T=T, muD_e=float(d[0]), muD_mu=float(d[1]),
               Ye=float(info["Y"][0]), Ymu=float(info["Y"][1]), seconds=time.time() - t0)
    row.update({k: float(v) for k, v in info.items() if k != "Y"})
    return row


def stencil():
    pts = []
    for mod in MODELS:
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                for (nn, TT) in ((n, T), (n * (1 + H), T), (n * (1 - H), T), (n, T * (1 + H)), (n, T * (1 - H))):
                    pts.append((mod, float(f"{nn:.8f}"), float(f"{TT:.8f}")))
    return list(dict.fromkeys(pts))


def run_points(nproc):
    p = _ckpt()
    done = set(json.loads(l)["key"] for l in p.read_text().splitlines() if l.strip()) if p.exists() else set()
    todo = [x for x in stencil() if A._key(*x) not in done]
    print(f"[rev7 npemu shift] {len(todo)} points to compute ({len(done)} cached)", flush=True)
    if todo:
        with Pool(nproc) as pool:
            for row in pool.imap_unordered(_job, todo):
                with p.open("a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                print(row["key"], round(row["muD_e"], 3), round(row["muD_mu"], 3), round(row["seconds"]), flush=True)


def analyse_shift():
    P = {}
    for l in _ckpt().read_text().splitlines():
        if l.strip():
            r = json.loads(l); P[r["key"]] = r
    rows = []
    for mod in MODELS:
        m = get(mod, "npemu")
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                g = lambda nn, TT, k: P[A._key(mod, float(f"{nn:.8f}"), float(f"{TT:.8f}"))][k]
                c = P[A._key(mod, float(f"{n:.8f}"), float(f"{T:.8f}"))]
                out = {}
                for tag, rel in (("", REL_J), ("_relhalf", REL_J / 2)):
                    J = m.jacobian(n, T, np.array([c["Ye"], c["Ymu"]]), rel=rel)
                    Jg = J.copy()
                    for i, k in ((2, "muD_e"), (3, "muD_mu")):
                        Jg[i, 0] -= (g(n * (1 + H), T, k) - g(n * (1 - H), T, k)) / (2 * H * n)
                        Jg[i, 1] -= (g(n, T * (1 + H), k) - g(n, T * (1 - H), k)) / (2 * H * T)
                    MU, cU = m._schur(J, n, [1], [1])
                    MR, cR = m._schur(Jg, n, [1, 2, 3], [1, 2, 3])
                    out[tag] = (MU, MR, cR - cU)
                MU, MR, dM = out[""]
                naive = m.moduli(n, T)
                rows.append(dict(model=mod, n_n0=r, T=T, muD_e=c["muD_e"], muD_mu=c["muD_mu"],
                                 Ye_shift=c["Ye"], Ymu_shift=c["Ymu"], Ye_naive=float(naive["Y"][0]),
                                 Ymu_naive=float(naive["Y"][1]), dMMR_naive=naive["dM"] / naive["M_R"],
                                 Q_naive=naive["Qmin"], dM_naive=naive["dM"], MU_shift=MU, MR_shift=MR, dM_shift=dM,
                                 dMMR_shift=dM / MR, Q_shift=qloc(MR, MU, dM), ratio_dM_shift_naive=dM / naive["dM"],
                                 dMMR_shift_relhalf=out["_relhalf"][2] / out["_relhalf"][1]))
                print(mod, r, T, "dM/MR naive %.4g shift %.4g Q %.1f" % (rows[-1]["dMMR_naive"], rows[-1]["dMMR_shift"],
                                                                       rows[-1]["Q_shift"]), flush=True)
    save_csv("eos_rev7_compose_npemu_shift.csv", rows, __file__, dict(N_LIST=N_LIST, T_LIST=T_LIST, h=H, rel=REL_J,
                                                                     regime="npemu",
                                                                     note="separate e and mu Urca balances"))
    return rows


def summarise(chk_summ, map_rows, shift_rows):
    S = dict(checks=chk_summ)
    if map_rows:
        for mod in MODELS:
            for reg in ("npe", "npemu"):
                rs = [r for r in map_rows if r["model"] == mod and r["regime"] == reg]
                S[f"maps|{mod}|{reg}"] = dict(
                    dMMR_max=float(max(r["dMMR"] for r in rs)),
                    argmax=[(r["n_n0"], r["T"]) for r in rs if r["dMMR"] == max(q["dMMR"] for q in rs)][0],
                    **{f"Qloc_min_n{x:g}": float(min(r["Qloc"] for r in rs if r["n_n0"] == x)) for x in (1.0, 2.0, 3.0)})
            ra = {(r["n_n0"], r["T"]): r for r in map_rows if r["model"] == mod and r["regime"] == "npe"}
            rb = {(r["n_n0"], r["T"]): r for r in map_rows if r["model"] == mod and r["regime"] == "npemu"}
            fac = [rb[k]["dM"] / ra[k]["dM"] for k in ra if ra[k]["dM"] > 0]
            S[f"maps|{mod}|muon_factor_dM"] = [float(min(fac)), float(max(fac))]
    if shift_rows:
        for mod in MODELS:
            rs = [r for r in shift_rows if r["model"] == mod]
            S[f"shift|{mod}"] = dict(
                dMMR_shift_max=float(max(r["dMMR_shift"] for r in rs)),
                factor_range=[float(min(r["ratio_dM_shift_naive"] for r in rs)),
                              float(max(r["ratio_dM_shift_naive"] for r in rs))],
                relhalf_max_abs_rel=float(max(abs(r["dMMR_shift_relhalf"] / r["dMMR_shift"] - 1) for r in rs)),
                **{f"Qshift_min_n{x:g}": float(min(r["Q_shift"] for r in rs if r["n_n0"] == x)) for x in N_LIST})
        S["shift|both"] = dict(
            dMMR_shift_max=float(max(r["dMMR_shift"] for r in shift_rows)),
            factor_range=[float(min(r["ratio_dM_shift_naive"] for r in shift_rows)),
                          float(max(r["ratio_dM_shift_naive"] for r in shift_rows))],
            **{f"Qshift_min_n{x:g}": float(min(r["Q_shift"] for r in shift_rows if r["n_n0"] == x)) for x in N_LIST})
    save_json("eos_rev7_compose_npemu_summary.json", S, __file__, dict(models=MODELS, N_LIST=N_LIST, T_LIST=T_LIST,
                                                                      MAP_X=list(MAP_X), MAP_T=list(MAP_T)))
    return S


def main(what="all"):
    chk, mp, sh = {}, [], []
    if what in ("checks", "all"):
        _, chk = checks()
    if what in ("maps", "all"):
        mp = maps()
    if what in ("shift", "all"):
        if "--analyse-only" not in sys.argv:
            run_points(int(os.environ.get("VIA1_NPROC", "10")))
        sh = analyse_shift()
    if what == "all":
        S = summarise(chk, mp, sh)
        print(json.dumps(S, indent=1, default=str)[:4000])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "all")
