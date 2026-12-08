"""Relaxation strength along the TRUE (finite-T, neutrino-transparent) beta-equilibrium path.

    python -m via1.eos.audit_shift [models...]        (default DD2 SLy4)   -- checkpointed, parallel

npe matter (as in Alford & Harris 2018 / Alford, Haber, Harris & Zhang 2021; muon Urca not included).
DEFINITIONS (background state (n, T), entropy per baryon s = total s/n):
  steady ("true") equilibrium:  Gamma_nd(dU+mU) = Gamma_ec(dU+mU)  <=>  dmu = mu_n - mu_p - mu_e = mu_Delta(n, T),
      computed with via1.eos.urca (full-phase-space dU, Fermi-surface mU), composition Y_ss(n, T).
  M_U       = n (dP/dn)_{s, Y}              at the steady background (Y = Y_ss)
  M_R^shift = n (dP/dn)  along the curve {dmu(n,T,Y) = mu_Delta(n,T), s/n = const}
            = Schur complement with constraint rows (s/n) and g = dmu - mu_Delta, whose Jacobian row is
              (d_n dmu - d_n mu_Delta, d_T dmu - d_T mu_Delta, d_Y dmu)
  dM^shift  = M_U - M_R^shift = A A_eff / |B_eff|,  A = n (d dmu/dn)_{s,Y}, A_eff = A - n (d mu_Delta/dn)_{s,Y},
              B_eff = (1/n)(d (dmu - mu_Delta)/dY)_{s,n}  (mu_Delta depends on T, and T changes with Y at fixed s)
              (not a perfect square: the steady state is not a thermodynamic
              equilibrium; dM^shift > 0 requires A_eff A > 0, checked)
  naive     : mu_Delta = 0 (Y_eq from dmu = 0, path dmu = 0) -- the values used previously.
  Variant (sensitivity, NOT the headline): chemical heating kept in the matter along the relaxed path,
      T ds = mu_Delta dY_p  (neutrino energy loss treated as a secular sink): entropy row  d(s/n) - (mu_Delta/T) dY.
Derivatives of mu_Delta: central differences on (n(1 +- h), T) and (n, T(1 +- h)), h = 0.04 (h = 0.08 check).
Also reported: neutrino cooling time t_cool = c_V T / Q_nu (Q from the dU emissivity integrals + Fermi-surface
mU with <E_nu> from urca.mU_mean_Enu_over_T), and omega t_cool at 1 kHz: the isentropic moduli require
omega t_cool >> 1.
Outputs: results/eos_audit_shift_points.jsonl (checkpoint), results/eos_audit_shift.csv.
"""
from __future__ import annotations
import os, sys, json, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool

N0 = 0.16
N_LIST = (1.0, 2.0, 3.0)
T_LIST = (1.0, 3.0, 5.0, 10.0)
H = 0.04
HBAR_MEVS = 6.582119569e-22


def _ckpt_path():
    from ..provenance import RESULTS
    return RESULTS / "eos_audit_shift_points.jsonl"


def _key(model, n, T):
    return f"{model}|{n:.8f}|{T:.8f}"


def _job(args):
    warnings.filterwarnings("ignore")
    model, n, T = args
    from .tables import get_matter
    from .urca import mu_delta, disps_at, dU_rate, mU_rates, mU_mean_Enu_over_T
    m = get_matter(model, "npe")
    t0 = time.time()
    d, info = mu_delta(m, n, T, xtol=2e-5, return_info=True)
    Y = info["Y"]
    dn, dp, de = disps_at(m, n, T, Y)[:3]
    _, Qnd, _ = dU_rate("nd", dn, dp, de, T, want_Q=True)
    _, Qec, _ = dU_rate("ec", dn, dp, de, T, want_Q=True)
    xi = d / T
    QmU = info["mU_nd"] * T * mU_mean_Enu_over_T(xi) + info["mU_ec"] * T * mU_mean_Enu_over_T(-xi)
    return dict(key=_key(model, n, T), model=model, n=n, T=T, mu_Delta=d, Ye=float(Y[0]),
                dU_nd=info["dU_nd"], dU_ec=info["dU_ec"], mU_nd=info["mU_nd"], mU_ec=info["mU_ec"],
                Q_dU=Qnd + Qec, Q_mU=QmU, seconds=time.time() - t0)


def stencil(models, hs=(H,), conv_models=()):
    pts = []
    for mod in models:
        hs_m = (H, 2 * H) if mod in conv_models else hs
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                pts.append((mod, n, T))
                for h in hs_m:
                    pts += [(mod, n * (1 + h), T), (mod, n * (1 - h), T), (mod, n, T * (1 + h)), (mod, n, T * (1 - h))]
    return pts


def run_points(pts, nproc=10):
    p = _ckpt_path()
    done = set()
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    todo = [x for x in pts if _key(*x) not in done]
    print(f"{len(todo)} points to compute ({len(done)} cached)", flush=True)
    if todo:
        with Pool(nproc) as pool:
            for row in pool.imap_unordered(_job, todo):
                with p.open("a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                print(row["key"], round(row["mu_Delta"], 4), round(row["seconds"]), flush=True)


def load_points():
    out = {}
    for line in _ckpt_path().read_text().splitlines():
        if line.strip():
            r = json.loads(line); out[r["key"]] = r
    return out


def shifted_moduli(m, n, T, Ye, dmuD_dn, dmuD_dT, kappa=0.0):
    """M_U, M_R^shift, dM^shift at background (n, T, Ye); kappa: entropy source T ds = kappa dY."""
    from .jacobian_semi import jacobian_semi
    J = jacobian_semi(m, n, T, np.array([[Ye]]))[0]
    Jg = J.copy()
    Jg[2, 0] -= dmuD_dn; Jg[2, 1] -= dmuD_dT
    Jg[1, 2] -= kappa / T
    MU, cU = m._schur(J, n, [1], [1])
    MR, cR = m._schur(Jg, n, [1, 2], [1, 2])
    # A, A_eff, B at fixed s (eliminate T with the entropy row of J)
    el = lambda row: (row[0] - row[1] * J[1, 0] / J[1, 1], row[2] - row[1] * J[1, 2] / J[1, 1])
    dn_, dY_ = el(J[2]); dng, dYg = el(Jg[2])
    A, Aeff, B, Beff = n * dn_, n * dng, dY_ / n, dYg / n
    return dict(M_U=MU, M_R=MR, dM=cR - cU, A=A, A_eff=Aeff, B=B, B_eff=Beff,
                dM_AAeffB=-A * Aeff / Beff if kappa == 0 else np.nan)


def analyse(models):
    from .tables import get_matter
    from ..provenance import save_csv
    P = load_points()
    conv = 1.0 / (HBAR_MEVS * 197.3269804 ** 3)          # MeV^4 -> fm^-3 s^-1
    rows = []
    for mod in models:
        m = get_matter(mod, "npe")
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                g = lambda nn, TT: P[_key(mod, nn, TT)]
                c = g(n, T)
                d_n = (g(n * (1 + H), T)["mu_Delta"] - g(n * (1 - H), T)["mu_Delta"]) / (2 * H * n)
                d_T = (g(n, T * (1 + H))["mu_Delta"] - g(n, T * (1 - H))["mu_Delta"]) / (2 * H * T)
                naive = m.moduli(n, T)
                sh = shifted_moduli(m, n, T, c["Ye"], d_n, d_T)
                heat = shifted_moduli(m, n, T, c["Ye"], d_n, d_T, kappa=c["mu_Delta"])
                # cooling time
                from .jacobian_semi import jacobian_semi
                J = jacobian_semi(m, n, T, np.array([[c["Ye"]]]))[0]
                cV = n * T * J[1, 1]                       # fm^-3 (k_B = 1), per volume
                Q = (c["Q_dU"] + c["Q_mU"]) * conv         # MeV fm^-3 s^-1
                tcool = cV * T / Q
                row = dict(model=mod, n_n0=r, T=T, mu_Delta=c["mu_Delta"], dmuD_dlnn=n * d_n, dmuD_dlnT=T * d_T,
                           Ye_naive=float(naive["Y"][0]), Ye_shift=c["Ye"],
                           MU_naive=naive["M_U"], MR_naive=naive["M_R"], dM_naive=naive["dM"],
                           dMMR_naive=naive["dM"] / naive["M_R"], Q_naive=naive["Qmin"],
                           MU_shift=sh["M_U"], MR_shift=sh["M_R"], dM_shift=sh["dM"], dM_AAeffB=sh["dM_AAeffB"],
                           dMMR_shift=sh["dM"] / sh["M_R"],
                           Q_shift=2 * np.sqrt(sh["M_R"] * sh["M_U"]) / sh["dM"] if sh["dM"] > 0 else np.inf,
                           A=sh["A"], A_eff=sh["A_eff"], B=sh["B"], B_eff=sh["B_eff"],
                           ratio_dM_shift_naive=sh["dM"] / naive["dM"],
                           dMMR_heatvariant=heat["dM"] / heat["M_R"],
                           t_cool_s=tcool, omega_tcool_1kHz=2 * np.pi * 1e3 * tcool,
                           dU_ec=c["dU_ec"], dU_nd=c["dU_nd"], mU_nd=c["mU_nd"], mU_ec=c["mU_ec"])
                # h = 0.08 check if available
                k2 = [_key(mod, n * (1 + 2 * H), T), _key(mod, n * (1 - 2 * H), T)]
                if all(k in P for k in k2):
                    row["dmuD_dlnn_h008"] = n * (P[k2[0]]["mu_Delta"] - P[k2[1]]["mu_Delta"]) / (4 * H * n)
                rows.append(row)
    keys = sorted({k for r_ in rows for k in r_}, key=lambda k: list(rows[0].keys()).index(k)
                  if k in rows[0] else 999)
    rows = [{k: r_.get(k, np.nan) for k in keys} for r_ in rows]
    save_csv("eos_audit_shift.csv", rows, __file__, dict(models=list(models), N_LIST=N_LIST, T_LIST=T_LIST, h=H,
                                                          regime="npe", note="see module docstring"))
    for r_ in rows:
        print(r_["model"], r_["n_n0"], r_["T"], "muD %.2f" % r_["mu_Delta"], "dM/MR naive %.4g shift %.4g (x%.3f)"
              % (r_["dMMR_naive"], r_["dMMR_shift"], r_["ratio_dM_shift_naive"]), "Q %.1f -> %.1f" %
              (r_["Q_naive"], r_["Q_shift"]), "wtc %.2g" % r_["omega_tcool_1kHz"])
    return rows




# ============================================================ npe mu (electron + muon Urca balances)
def _ckpt_mu():
    from ..provenance import RESULTS
    return RESULTS / "eos_audit_shift_npemu_points.jsonl"


def _job_mu(args):
    warnings.filterwarnings("ignore")
    model, n, T = args
    from .tables import get_matter
    from .urca import mu_delta_npemu
    m = get_matter(model, "npemu")
    t0 = time.time()
    d, info = mu_delta_npemu(m, n, T, return_info=True)
    row = dict(key=_key(model, n, T), model=model, n=n, T=T, muD_e=float(d[0]), muD_mu=float(d[1]),
               Ye=float(info["Y"][0]), Ymu=float(info["Y"][1]), seconds=time.time() - t0)
    row.update({k: float(v) for k, v in info.items() if k != "Y"})
    return row


def run_points_mu(pts, nproc=10):
    p = _ckpt_mu()
    done = set(json.loads(l)["key"] for l in p.read_text().splitlines() if l.strip()) if p.exists() else set()
    todo = [x for x in pts if _key(*x) not in done]
    print(f"[npemu] {len(todo)} points to compute ({len(done)} cached)", flush=True)
    if todo:
        with Pool(nproc) as pool:
            for row in pool.imap_unordered(_job_mu, todo):
                with p.open("a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                print(row["key"], round(row["muD_e"], 3), round(row["muD_mu"], 3), round(row["seconds"]), flush=True)


def analyse_mu(models):
    """npe mu: M_R^shift with both constraint rows g_l = dmu_l - mu_Delta^l(n, T), l = e, mu."""
    from .tables import get_matter
    from .jacobian_semi import jacobian_semi
    from ..provenance import save_csv
    P = {json.loads(l)["key"]: json.loads(l) for l in _ckpt_mu().read_text().splitlines() if l.strip()}
    rows = []
    for mod in models:
        m = get_matter(mod, "npemu")
        for r in N_LIST:
            for T in T_LIST:
                n = N0 * r
                g = lambda nn, TT, k: P[_key(mod, nn, TT)][k]
                c = P[_key(mod, n, T)]
                J = jacobian_semi(m, n, T, np.array([[c["Ye"], c["Ymu"]]]))[0]
                Jg = J.copy()
                for i, k in ((2, "muD_e"), (3, "muD_mu")):
                    Jg[i, 0] -= (g(n * (1 + H), T, k) - g(n * (1 - H), T, k)) / (2 * H * n)
                    Jg[i, 1] -= (g(n, T * (1 + H), k) - g(n, T * (1 - H), k)) / (2 * H * T)
                MU, cU = m._schur(J, n, [1], [1])
                MR, cR = m._schur(Jg, n, [1, 2, 3], [1, 2, 3])
                naive = m.moduli(n, T)
                dM = cR - cU
                rows.append(dict(model=mod, n_n0=r, T=T, muD_e=c["muD_e"], muD_mu=c["muD_mu"],
                                 Ye_shift=c["Ye"], Ymu_shift=c["Ymu"], Ye_naive=float(naive["Y"][0]),
                                 Ymu_naive=float(naive["Y"][1]),
                                 dMMR_naive=naive["dM"] / naive["M_R"], Q_naive=naive["Qmin"],
                                 dM_naive=naive["dM"], MU_shift=MU, MR_shift=MR, dM_shift=dM, dMMR_shift=dM / MR,
                                 Q_shift=2 * np.sqrt(MR * MU) / dM if dM > 0 else np.inf,
                                 ratio_dM_shift_naive=dM / naive["dM"]))
    save_csv("eos_audit_shift_npemu.csv", rows, __file__, dict(models=list(models), N_LIST=N_LIST, T_LIST=T_LIST,
                                                                h=H, regime="npemu",
                                                                note="separate e and mu Urca balances"))
    for r_ in rows:
        print("[npemu]", r_["model"], r_["n_n0"], r_["T"], "muD e %.2f mu %.2f" % (r_["muD_e"], r_["muD_mu"]),
              "dM/MR naive %.4g shift %.4g (x%.3f)" % (r_["dMMR_naive"], r_["dMMR_shift"], r_["ratio_dM_shift_naive"]),
              "Q %.1f -> %.1f" % (r_["Q_naive"], r_["Q_shift"]))
    return rows


def main_mu(models):
    if "--analyse-only" not in sys.argv:
        run_points_mu(stencil(models, (H,)), int(os.environ.get("VIA1_NPROC", "10")))
    analyse_mu(models)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    models = args or ["DD2", "SLy4"]
    if "--npemu" in sys.argv:
        main_mu(models)
        sys.exit(0)
    conv = models[:1] if "--conv" in sys.argv else ()
    if "--analyse-only" not in sys.argv:
        run_points(stencil(models, (H,), conv), int(os.environ.get("VIA1_NPROC", "10")))
    analyse(models)
