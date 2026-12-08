"""finite-T shift of beta equilibrium for the two CompOSE tables SFHo and HS(DD2) (npe).

    VIA1_COMPOSE_DIR=<dir> PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev6_shift_compose [--analyse-only]
        (checkpointed, parallel; VIA1_NPROC, default 4)

WHAT THE TABLES PROVIDE (CompOSE data sheets eos.pdf inside each eos.zip, p. 4, "eos.micro : available"):
  index 10041 : Dirac effective mass divided by particle mass  m^D_n / m_n
  index 11041 : Dirac effective mass divided by particle mass  m^D_p / m_p
  index 10051 : relativistic vector self-energy V_n  [MeV]
  index 11051 : relativistic vector self-energy V_p  [MeV]
  (CompOSE micro index = 1000 I_particle + J_quantity; I = 10 n, 11 p; J = 41 Dirac mass, 51 vector self-energy.)
  eos.micro rows: iT inb iyq N (index value) x N, on the same (T, n_B, Y_q) grid as eos.thermo.
  m_n, m_p: header of eos.thermo (939.56535, 938.27201 MeV for both tables).
  Chemical potentials (eos.thermo, see compose.py): mu_n = mu_b, mu_p = mu_b + mu_q, mu_e = mu_l - mu_q.
These are exactly the inputs of the RMF dispersion relation E_N = sqrt(k^2 + m*_N^2) + U_N used by the Urca rates
(urca.py, [AHHZ21] Eq. (8)).

RATE INPUTS (differences w.r.t. the analytic RMF path in urca.nucleon_disps, documented):
  m*_N   = (m^D_N/m_N) m_N from eos.micro (cubic B-spline in (ln T, ln n_B, Y_q), same as compose.py);
  mu_N   = table chemical potentials (interpolated);
  U_N    = mu_N - nu_N, nu_N = effective chemical potential of a free relativistic Fermi gas of mass m*_N at the
           nucleon density n_N (same construction as for the analytic RMFs).  The tabulated V_N is NOT used in the
           rates; U_N - V_N is reported as a consistency check of the table (it must vanish for uniform RMF matter);
  n_n, n_p = n_B (1 - Y_q), n_B Y_q (uniform nucleonic matter; the nuclear mass fractions from eos.compo are
           reported as a check at n >= n0);
  electron: Disp('rel', m_e, U=0, mu_e(table), n_B Y_q), i.e. the table mu_e (so that Dmu = mu_n - mu_p - mu_e = -mu_l
           in the rates is exactly the table's Delta mu solved for by urca.Y_at_dmu); the ideal-gas value is compared.
METHOD: identical to audit_shift.py (N_LIST x T_LIST, n0 = 0.16 fm^-3, stencil h = 0.04, h = 0.08 convergence
  check, same steady-state solver urca.mu_delta with the same tolerance, same Schur-complement definition of
  M_R^shift with constraint rows (s/n, dmu - mu_Delta)).  The only difference: the (P, s/n, dmu) Jacobian is the
  4th-order finite-difference Jacobian of the table interpolant with rel = 0.03 (as in CompOSEMatter.moduli; a table
  has no nucleon model for jacobian_semi); rel = 0.015 is reported as a check.
Outputs: results/eos_rev6_shift_compose_points.jsonl (checkpoint), results/eos_rev6_shift_compose.csv,
  results/eos_rev6_shift_compose_checks.csv (rate inputs: table vs analytic DD2, U - V, electrons, nuclei),
  results/eos_rev6_shift_compose.json (summary + validations).
"""
from __future__ import annotations
import os, sys, json, time, warnings, zipfile, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from scipy import ndimage

from .compose import CompOSEMatter, load_table, _BSpline3
from . import audit_shift as A
from .constants import ME

MODELS = {"SFHo_tab": "sfho", "DD2_tab": "dd2"}
N0 = A.N0
N_LIST = A.N_LIST
T_LIST = A.T_LIST
H = A.H
REL_J = 0.03
MICRO_IDX = (10041, 11041, 10051, 11051)


def _base():
    b = os.environ.get("VIA1_COMPOSE_DIR", "")
    if not b:
        raise RuntimeError("VIA1_COMPOSE_DIR is not set")
    return Path(b)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_micro(name, base=None):
    """eos.micro (read from eos.zip, never extracted/executed) -> arrays (nT, nnb, nyq) of
    msn_r = m^D_n/m_n, msp_r = m^D_p/m_p, Vn, Vp [MeV].  Cached in <base>/<name>/micro_rev6.npz."""
    d = Path(base or _base()) / name
    cache = d / "micro_rev6.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    t = load_table(name, base or _base())
    shape = (len(t["T"]), len(t["nb"]), len(t["yq"]))
    arr = {k: np.full(shape, np.nan) for k in ("msn_r", "msp_r", "Vn", "Vp")}
    keymap = dict(zip(MICRO_IDX, ("msn_r", "msp_r", "Vn", "Vp")))
    nbad = 0
    with zipfile.ZipFile(d / "eos.zip") as zf, zf.open("eos.micro") as f:
        for raw in f:
            p = raw.split()
            if not p:
                continue
            i, j, k, nq = int(p[0]) - 1, int(p[1]) - 1, int(p[2]) - 1, int(p[3])
            for q in range(nq):
                idx = int(p[4 + 2 * q]); val = float(p[5 + 2 * q])
                if idx in keymap:
                    arr[keymap[idx]][i, j, k] = val
                else:
                    nbad += 1
    arr["n_unknown_index"] = np.array(nbad)
    arr["zip_sha256"] = np.array(sha256(d / "eos.zip"))
    np.savez(cache, **arr)
    return arr


class CompOSEUrcaMatter(CompOSEMatter):
    """CompOSE npe matter + the microscopic quantities needed by the Urca rates (urca.disps_at hook)."""

    Y_bracket = (0.0105, 0.595)          # table Y_q range [0.01, 0.6]

    def __init__(self, name, base=None, nb_range=(0.01, 1.85), T_range=(0.1, 100.0)):
        base = base or _base()
        super().__init__(name, "npe", base=base, nb_range=nb_range, T_range=T_range)
        self.table_name = name
        t = load_table(name, base)
        mi = load_micro(name, base)
        self.mp = float(t["mp"])
        iT = np.where((t["T"] >= T_range[0] * 0.7) & (t["T"] <= T_range[1] * 1.5))[0]
        iN = np.where((t["nb"] >= nb_range[0] * 0.6) & (t["nb"] <= nb_range[1] * 1.5))[0]
        sl = np.ix_(iT, iN, np.arange(len(t["yq"])))
        mk = lambda a: _BSpline3(ndimage.spline_filter(np.ascontiguousarray(a), order=3, mode="mirror"), self)
        for key, a in (("msn_r", mi["msn_r"]), ("msp_r", mi["msp_r"]), ("Vn", mi["Vn"]), ("Vp", mi["Vp"])):
            assert np.all(np.isfinite(a[sl])), f"{name}: eos.micro {key} incomplete on the used grid"
        self._mun = mk((t["mub"][sl] + 1) * self.mn)
        self._muq = mk(t["muq"][sl] * self.mn)
        self._msn = mk(mi["msn_r"][sl] * self.mn)
        self._msp = mk(mi["msp_r"][sl] * self.mp)
        self._Vn = mk(mi["Vn"][sl]); self._Vp = mk(mi["Vp"][sl])

    def micro(self, n, T, Ye):
        T = max(float(T), self.Tmin)
        pts = np.array([np.log(T), np.log(float(n)), float(Ye)])
        f = lambda s: float(s(pts))
        mun, muq, mul = f(self._mun), f(self._muq), f(self._mul)
        return dict(mu_n=mun, mu_p=mun + muq, mu_e=mul - muq, ms_n=f(self._msn), ms_p=f(self._msp),
                    V_n=f(self._Vn), V_p=f(self._Vp))

    def urca_disps(self, n, T, Y):
        from .urca import Disp
        from .fermi import rfg_mu_from_n
        Ye = float(np.atleast_1d(Y)[0])
        m = self.micro(n, T, Ye)
        out = []
        for nq, ms, mu in ((n * (1 - Ye), m["ms_n"], m["mu_n"]), (n * Ye, m["ms_p"], m["mu_p"])):
            nu = float(rfg_mu_from_n(nq, ms, T))
            out.append(Disp("rel", ms, mu - nu, mu, nq))
        out.append(Disp("rel", ME, 0.0, m["mu_e"], n * Ye))
        return out


# ------------------------------------------------------------------ checkpointed steady-state points
_M = {}


def get(model):
    if model not in _M:
        _M[model] = CompOSEUrcaMatter(MODELS[model])
    return _M[model]


def _ckpt():
    from ..provenance import RESULTS
    return RESULTS / "eos_rev6_shift_compose_points.jsonl"


def _job(args):
    warnings.filterwarnings("ignore")
    model, n, T = args
    from .urca import mu_delta, dU_rate, mU_mean_Enu_over_T
    m = get(model)
    t0 = time.time()
    d, info = mu_delta(m, n, T, xtol=2e-5, return_info=True)
    Y = info["Y"]
    dn, dp, de = m.urca_disps(n, T, Y)
    _, Qnd, _ = dU_rate("nd", dn, dp, de, T, want_Q=True)
    _, Qec, _ = dU_rate("ec", dn, dp, de, T, want_Q=True)
    xi = d / T
    QmU = info["mU_nd"] * T * mU_mean_Enu_over_T(xi) + info["mU_ec"] * T * mU_mean_Enu_over_T(-xi)
    return dict(key=A._key(model, n, T), model=model, n=n, T=T, mu_Delta=d, Ye=float(Y[0]),
                dU_nd=info["dU_nd"], dU_ec=info["dU_ec"], mU_nd=info["mU_nd"], mU_ec=info["mU_ec"],
                Q_dU=Qnd + Qec, Q_mU=QmU, ms_n=dn.ms, ms_p=dp.ms, U_n=dn.U, U_p=dp.U, seconds=time.time() - t0)


def stencil(models, hs=(H, 2 * H)):
    pts = []
    for mod in models:
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                pts.append((mod, n, T))
                for h in hs:
                    pts += [(mod, n * (1 + h), T), (mod, n * (1 - h), T), (mod, n, T * (1 + h)), (mod, n, T * (1 - h))]
    # base points first (so that partial runs are useful), then the stencils
    centre = {(m_, N0 * r, T) for m_ in models for r in N_LIST for T in T_LIST}
    seen, out = set(), []
    for x in sorted(pts, key=lambda x: x not in centre):
        if A._key(*x) not in seen:
            seen.add(A._key(*x)); out.append(x)
    return out


def run_points(pts, nproc):
    p = _ckpt()
    done = set(json.loads(l)["key"] for l in p.read_text().splitlines() if l.strip()) if p.exists() else set()
    todo = [x for x in pts if A._key(*x) not in done]
    print(f"{len(todo)} points to compute ({len(done)} cached)", flush=True)
    if todo:
        with Pool(nproc) as pool:
            for row in pool.imap_unordered(_job, todo):
                with p.open("a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                print(row["key"], round(row["mu_Delta"], 4), round(row["seconds"]), flush=True)


def load_points():
    return {json.loads(l)["key"]: json.loads(l) for l in _ckpt().read_text().splitlines() if l.strip()}


# ------------------------------------------------------------------ moduli along the steady path
def shifted_moduli(m, n, T, Ye, dmuD_dn, dmuD_dT, rel=REL_J, kappa=0.0):
    """As audit_shift.shifted_moduli, with the finite-difference table Jacobian."""
    J = m.jacobian(n, T, np.array([Ye]), rel=rel)
    Jg = J.copy()
    Jg[2, 0] -= dmuD_dn; Jg[2, 1] -= dmuD_dT
    Jg[1, 2] -= kappa / T
    MU, cU = m._schur(J, n, [1], [1])
    MR, cR = m._schur(Jg, n, [1, 2], [1, 2])
    el = lambda row: (row[0] - row[1] * J[1, 0] / J[1, 1], row[2] - row[1] * J[1, 2] / J[1, 1])
    dn_, dY_ = el(J[2]); dng, dYg = el(Jg[2])
    return dict(M_U=MU, M_R=MR, dM=cR - cU, A=n * dn_, A_eff=n * dng, B=dY_ / n, B_eff=dYg / n, J=J)


def analyse(models=tuple(MODELS)):
    P = load_points()
    conv = 1.0 / (A.HBAR_MEVS * 197.3269804 ** 3)
    rows = []
    for mod in models:
        m = get(mod)
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                g = lambda nn, TT: P[A._key(mod, nn, TT)]["mu_Delta"]
                c = P[A._key(mod, n, T)]
                der = {}
                for hh in (H, 2 * H):
                    der[hh] = ((g(n * (1 + hh), T) - g(n * (1 - hh), T)) / (2 * hh * n),
                               (g(n, T * (1 + hh)) - g(n, T * (1 - hh))) / (2 * hh * T))
                d_n, d_T = der[H]
                naive = m.moduli(n, T)
                sh = shifted_moduli(m, n, T, c["Ye"], d_n, d_T)
                sh2 = shifted_moduli(m, n, T, c["Ye"], *der[2 * H])
                shr = shifted_moduli(m, n, T, c["Ye"], d_n, d_T, rel=REL_J / 2)
                heat = shifted_moduli(m, n, T, c["Ye"], d_n, d_T, kappa=c["mu_Delta"])
                cV = n * T * sh["J"][1, 1]
                tcool = cV * T / ((c["Q_dU"] + c["Q_mU"]) * conv)
                Qs = lambda s: 2 * np.sqrt(s["M_R"] * s["M_U"]) / s["dM"] if s["dM"] > 0 else np.inf
                rows.append(dict(
                    model=mod, n_n0=r, T=T, mu_Delta=c["mu_Delta"], dmuD_dlnn=n * d_n, dmuD_dlnT=T * d_T,
                    dmuD_dlnn_h008=n * der[2 * H][0], dmuD_dlnT_h008=T * der[2 * H][1],
                    Ye_naive=float(naive["Y"][0]), Ye_shift=c["Ye"],
                    MU_naive=naive["M_U"], MR_naive=naive["M_R"], dM_naive=naive["dM"],
                    dMMR_naive=naive["dM"] / naive["M_R"], Q_naive=naive["Qmin"],
                    MU_shift=sh["M_U"], MR_shift=sh["M_R"], dM_shift=sh["dM"], dMMR_shift=sh["dM"] / sh["M_R"],
                    Q_shift=Qs(sh), A=sh["A"], A_eff=sh["A_eff"], B=sh["B"], B_eff=sh["B_eff"],
                    dM_AAeffB=-sh["A"] * sh["A_eff"] / sh["B_eff"],
                    ratio_dM_shift_naive=sh["dM"] / naive["dM"],
                    dMMR_shift_h008=sh2["dM"] / sh2["M_R"], dMMR_shift_relJ0015=shr["dM"] / shr["M_R"],
                    dMMR_heatvariant=heat["dM"] / heat["M_R"],
                    t_cool_s=tcool, omega_tcool_1kHz=2 * np.pi * 1e3 * tcool,
                    dU_ec=c["dU_ec"], dU_nd=c["dU_nd"], mU_nd=c["mU_nd"], mU_ec=c["mU_ec"],
                    ms_n=c["ms_n"], ms_p=c["ms_p"], U_n=c["U_n"], U_p=c["U_p"]))
    return rows


# ------------------------------------------------------------------ rate-input checks
def checks():
    """(i) table U = mu - nu vs tabulated V; (ii) table mu_e vs ideal electron gas; (iii) HS(DD2) vs analytic DD2
    rate inputs and rates at the same (n, T, Y_e); (iv) nucleon mass fraction (eos.compo) at n >= n0."""
    from .rmf import DDRMF
    from .urca import nucleon_disps, lepton_disp, dU_rate, mU_rates
    from .fermi import rfg_mu_from_n
    from .rev4_subsat import compo_fractions
    out = []
    ddrmf = DDRMF()
    for mod, name in MODELS.items():
        m = get(mod)
        comp = compo_fractions(_base() / name)
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                Y = m.equilibrium_T(n, T)
                Ye = float(Y[0])
                mi = m.micro(n, T, Ye)
                dn, dp, de = m.urca_disps(n, T, Y)
                row = dict(model=mod, n_n0=r, T=T, Ye=Ye, ms_n=dn.ms, ms_p=dp.ms, U_n=dn.U, U_p=dp.U,
                           V_n=mi["V_n"], V_p=mi["V_p"], UminusV_n=dn.U - mi["V_n"], UminusV_p=dp.U - mi["V_p"],
                           mu_e_table=mi["mu_e"], mu_e_ideal=float(rfg_mu_from_n(n * Ye, ME, T)))
                # nucleon mass fraction at the nearest tabulated T node / grid point (eos.compo)
                kT = int(np.argmin(np.abs(np.log(comp["T"]) - np.log(T))))
                i = int(np.argmin(np.abs(np.log(comp["nb"]) - np.log(n)))); j = int(np.argmin(np.abs(comp["yq"] - Ye)))
                row.update(compo_T=float(comp["T"][kT]), X_nucleons=float(comp["Yn"][kT, i, j] + comp["Yp"][kT, i, j]))
                rn = dU_rate("nd", dn, dp, de, T); rc = dU_rate("ec", dn, dp, de, T)
                mn_, mc_ = mU_rates(dn, dp, de, T)
                row.update(dU_nd=rn, dU_ec=rc, mU_nd=mn_, mU_ec=mc_)
                if mod == "DD2_tab":
                    an, ap = nucleon_disps(ddrmf, n * (1 - Ye), n * Ye, T)
                    ae = lepton_disp(n * Ye, ME, T)
                    row.update(an_ms_n=an.ms, an_ms_p=ap.ms, an_U_n=an.U, an_U_p=ap.U, an_mu_n=an.mu, an_mu_p=ap.mu,
                               an_mu_e=ae.mu, tab_mu_n=dn.mu, tab_mu_p=dp.mu,
                               an_dmu=an.mu - ap.mu - ae.mu, tab_dmu=dn.mu - dp.mu - de.mu,
                               an_dU_nd=dU_rate("nd", an, ap, ae, T), an_dU_ec=dU_rate("ec", an, ap, ae, T))
                    row["an_mU_nd"], row["an_mU_ec"] = mU_rates(an, ap, ae, T)
                out.append(row)
    return out


def _analytic_dd2():
    """Analytic DD2 (rev5, npe) rows for the comparison."""
    import csv
    from ..provenance import RESULTS
    p = RESULTS / "eos_rev5_shift_npe.csv"
    rows = [r for r in csv.DictReader(l for l in p.open() if not l.startswith("#"))]
    return {(float(r["n_n0"]), float(r["T"])): r for r in rows if r["model"] == "DD2"}


def hot_table_check():
    """Validation (a'): naive Delta M of this module = the existing CompOSE pipeline (results/eos_tab_hot_npe_SFHo_
    tab_s{1,2}.csv, written by make_mode_tables.py): recompute at the stored (n, T) closest to n0, 2n0, 3n0."""
    import csv
    from ..provenance import RESULTS
    out = []
    m = get("SFHo_tab")
    for s in (1, 2):
        p = RESULTS / f"eos_tab_hot_npe_SFHo_tab_s{s}.csv"
        rows = [r for r in csv.DictReader(l for l in p.open() if not l.startswith("#"))]
        for r in N_LIST:
            b = min(rows, key=lambda x: abs(float(x["n"]) - r * N0))
            n, T = float(b["n"]), float(b["T"])
            mod = m.moduli(n, T)
            out.append(dict(s=s, n=n, T=T, dM_stored=float(b["dM"]), dM_now=mod["dM"],
                            rel_diff=mod["dM"] / float(b["dM"]) - 1))
    return out


def write(rows, chk, hot):
    from ..provenance import save_csv, save_json
    base = _base()
    prov = dict(models=MODELS, N_LIST=N_LIST, T_LIST=T_LIST, n0=N0, h=H, h_check=2 * H, rel_jacobian=REL_J,
                regime="npe", method_module="src/via1/eos/audit_shift.py (same definitions)",
                micro_columns=dict(zip(map(str, MICRO_IDX), ("m^D_n/m_n", "m^D_p/m_p", "V_n [MeV]", "V_p [MeV]"))),
                eos_zip_sha256={k: str(load_micro(v)["zip_sha256"]) for k, v in MODELS.items()},
                data_dir_env="VIA1_COMPOSE_DIR")
    save_csv("eos_rev6_shift_compose.csv", rows, __file__, prov)
    keys = list(dict.fromkeys(k for c in chk for k in c))
    save_csv("eos_rev6_shift_compose_checks.csv", [{k: c.get(k, np.nan) for k in keys} for c in chk], __file__, prov)
    an = _analytic_dd2()
    summ = {}
    for mod in MODELS:
        R = [r for r in rows if r["model"] == mod]
        b0 = max(R, key=lambda r: r["dMMR_naive"]); b1 = max(R, key=lambda r: r["dMMR_shift"])
        rat = [r["ratio_dM_shift_naive"] for r in R]
        s = dict(max_dMMR_naive=dict(value=b0["dMMR_naive"], n_n0=b0["n_n0"], T=b0["T"]),
                 max_dMMR_shift=dict(value=b1["dMMR_shift"], n_n0=b1["n_n0"], T=b1["T"]),
                 ratio_shift_naive_range=[min(rat), max(rat)],
                 n_negative_dM_shift=int(sum(r["dM_shift"] <= 0 for r in R)),
                 Qmin_by_density={})
        for nn in N_LIST:
            sel = [r for r in R if r["n_n0"] == nn]
            s["Qmin_by_density"][f"{nn:g}n0"] = dict(
                Q_naive_min=min(r["Q_naive"] for r in sel), Q_shift_min=min(r["Q_shift"] for r in sel),
                Q_naive_min_T_le5=min(r["Q_naive"] for r in sel if r["T"] <= 5),
                Q_shift_min_T_le5=min(r["Q_shift"] for r in sel if r["T"] <= 5),
                dMMR_naive_max=max(r["dMMR_naive"] for r in sel), dMMR_shift_max=max(r["dMMR_shift"] for r in sel))
        # validations
        T1 = [r for r in R if r["T"] == min(T_LIST)]
        s["validation_a_smallT"] = dict(T=min(T_LIST), max_abs_muDelta_over_T=max(abs(r["mu_Delta"]) / r["T"] for r in T1),
                                        max_abs_ratio_minus1=max(abs(r["ratio_dM_shift_naive"] - 1) for r in T1))
        s["validation_c_fd"] = dict(
            max_rel_diff_dMMR_shift_h004_vs_h008=max(abs(r["dMMR_shift_h008"] / r["dMMR_shift"] - 1) for r in R),
            max_rel_diff_dMMR_shift_relJ_003_vs_0015=max(abs(r["dMMR_shift_relJ0015"] / r["dMMR_shift"] - 1) for r in R),
            max_abs_diff_dmuD_dlnn_h004_vs_h008_MeV=max(abs(r["dmuD_dlnn_h008"] - r["dmuD_dlnn"]) for r in R),
            max_abs_diff_dmuD_dlnT_h004_vs_h008_MeV=max(abs(r["dmuD_dlnT_h008"] - r["dmuD_dlnT"]) for r in R))
        C = [c for c in chk if c["model"] == mod]
        s["checks"] = dict(max_abs_U_minus_V_MeV=max(max(abs(c["UminusV_n"]), abs(c["UminusV_p"])) for c in C),
                           max_abs_mue_table_minus_ideal_MeV=max(abs(c["mu_e_table"] - c["mu_e_ideal"]) for c in C),
                           min_nucleon_mass_fraction=min(c["X_nucleons"] for c in C))
        summ[mod] = s
    # validation (b): HS(DD2) vs analytic DD2
    cmp = []
    for c in [c for c in chk if c["model"] == "DD2_tab"]:
        cmp.append(dict(n_n0=c["n_n0"], T=c["T"], d_ms_n=c["ms_n"] - c["an_ms_n"], d_ms_p=c["ms_p"] - c["an_ms_p"],
                        d_U_n=c["U_n"] - c["an_U_n"], d_U_p=c["U_p"] - c["an_U_p"],
                        rate_ratio_dU_ec=c["dU_ec"] / c["an_dU_ec"], rate_ratio_mU_ec=c["mU_ec"] / c["an_mU_ec"]))
    for r in [r for r in rows if r["model"] == "DD2_tab"]:
        a = an.get((r["n_n0"], r["T"]))
        if a:
            x = next(x for x in cmp if x["n_n0"] == r["n_n0"] and x["T"] == r["T"])
            x.update(muDelta_tab=r["mu_Delta"], muDelta_an=float(a["mu_Delta"]),
                     ratio_tab=r["ratio_dM_shift_naive"], ratio_an=float(a["ratio_dM_shift_naive"]),
                     dMMR_shift_tab=r["dMMR_shift"], dMMR_shift_an=float(a["dMMR_shift"]),
                     dMMR_naive_tab=r["dMMR_naive"], dMMR_naive_an=float(a["dMMR_naive"]))
    summ["validation_b_HSDD2_vs_analytic_DD2"] = cmp
    summ["validation_a_hot_table_naive_dM"] = hot
    rat_all = [r["ratio_dM_shift_naive"] for r in rows]
    summ["both_tables"] = dict(ratio_shift_naive_range=[min(rat_all), max(rat_all)],
                               max_dMMR_naive=max(r["dMMR_naive"] for r in rows),
                               max_dMMR_shift=max(r["dMMR_shift"] for r in rows))
    save_json("eos_rev6_shift_compose.json", summ, __file__, prov)
    return summ


def main():
    if "--analyse-only" not in sys.argv:
        run_points(stencil(list(MODELS)), int(os.environ.get("VIA1_NPROC", "4")))
    rows = analyse()
    chk = checks()
    hot = hot_table_check()
    summ = write(rows, chk, hot)
    for r in rows:
        print(r["model"], r["n_n0"], r["T"], "muD %.3f" % r["mu_Delta"], "dM/MR naive %.4g shift %.4g (x%.3f)"
              % (r["dMMR_naive"], r["dMMR_shift"], r["ratio_dM_shift_naive"]),
              "Q %.1f -> %.1f" % (r["Q_naive"], r["Q_shift"]), "wtc %.2g" % r["omega_tcool_1kHz"])
    print(json.dumps({k: v for k, v in summ.items() if k in MODELS or k == "both_tables"}, indent=1, default=float))


if __name__ == "__main__":
    main()
