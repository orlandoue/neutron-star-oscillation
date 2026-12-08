"""Trapped-regime audit: (i) method agreement after the semi-analytic Jacobian fix; (ii) recomputed maxima;
(iii) trapped muon flavour (Y_Lmu = Y_mu + Y_numu - Y_numubar = 0 conserved separately).

    python -m via1.eos.audit_trapped [models...]     (one process per model; checkpoint = per-model CSV)

DEFINITIONS (all regimes: s = TOTAL entropy per baryon incl. nu_e, nubar_e [and nu_mu, nubar_mu] and photons):
  'trapped'    (npe nu_e; previous paper regime): frozen = fixed (Y_e, Y_nu) at fixed Y_L;
               M_U = n (dP/dn)_{s, Y_e},  M_R = n (dP/dn)_{s, mu_n + mu_nue = mu_p + mu_e}.
  'trapped_mu' (npe mu nu_e nu_mu): Y = (Y_e, Y_mu) at fixed Y_Le and Y_Lmu = 0;
               M_U = n (dP/dn)_{s, Y_e, Y_mu},  M_R = n (dP/dn)_{s, both channels in equilibrium};
               dM_ch0 = e-channel only relaxes (mu frozen), dM_ch1 = mu-channel only.
  heat-inclusive total (as in the paper): (M_U - M_R,T)/M_R,T with M_R,T the isothermal equilibrium modulus.
Grid: n = (0.5..4) n0 (N_MAP of run_phase3), Y_L = 0.1-0.4, T = 10-50 MeV.
Three-method check: Schur (dM), A^T|B|^-1 A (dM_AB), and path differentiation (order 6, h = 1e-3) at
Y_L = 0.1, T = 10 MeV (worst case of the old Jacobian: Y_nu ~ 0) and Y_L = 0.3, T = 30 MeV for all n.
Outputs: results/eos_audit_trapped_<model>.csv, results/eos_audit_trapped_summary.json.
"""
from __future__ import annotations
import os, sys, csv, json, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool

N0 = 0.16
N_MAP = N0 * np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
YL_TRAP = (0.1, 0.2, 0.3, 0.4)
T_TRAP = (10.0, 20.0, 30.0, 50.0)
PATH_SET = {(0.1, 10.0), (0.3, 30.0)}
ANALYTIC_ADMISSIBLE = ("SLy4", "SLy4_L76", "SLy4_L106", "NL3", "FSU2", "DD2", "FSU2wr_0.02", "FSU2wr_0.04",
                       "FSU2wr_0.06", "NL3wr_0.03", "NL3wr_0.06")


def old_map(model):
    from ..provenance import RESULTS
    p = RESULTS / f"eos_map_{model}.csv"
    out = {}
    if p.exists():
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            if r["regime"] == "trapped":
                out[(round(float(r["YL"]), 3), round(float(r["n"]), 6), round(float(r["T"]), 3))] = float(r["dM"])
    return out


def run_model(model):
    warnings.filterwarnings("ignore")
    from .matter import Matter
    from .tables import get_nucleons
    from ..provenance import save_csv
    t0 = time.time()
    old = old_map(model)
    rows = []
    for regime in ("trapped", "trapped_mu"):
        for YL in YL_TRAP:
            m = Matter(get_nucleons(model), regime, YL)
            for T in T_TRAP:
                Y0 = None
                for n in N_MAP:
                    n = float(n)
                    try:
                        Y = m.equilibrium_T(n, T, Y0=Y0)
                    except Exception:
                        Y = m.equilibrium_T(n, T)
                    Y0 = Y
                    o = m.moduli(n, T, Y=Y)
                    row = dict(model=model, regime=regime, YL=YL, n=n, n_n0=n / N0, T=T, Ye=float(Y[0]),
                               Ymu=float(o.get("Ymu", 0.0)), Ynu=float(o.get("Ynu", 0.0)), sbar=o["sbar"],
                               M_U=o["M_U"], M_R=o["M_R"], dM=o["dM"], dM_AB=o["dM_AB"],
                               dM_ch0=o["dM_ch0"], dM_ch1=o.get("dM_ch1", 0.0),
                               dM_over_MR=o["dM"] / o["M_R"], Qmin=o["Qmin"], M_R_T=o["M_R_T"],
                               total_with_heat=(o["M_U"] - o["M_R_T"]) / o["M_R_T"],
                               rel_Schur_AB=abs(o["dM"] - o["dM_AB"]) / abs(o["dM"]),
                               dM_old_fd=old.get((YL, round(n, 6), T), np.nan) if regime == "trapped" else np.nan,
                               dM_path=np.nan, rel_Schur_path=np.nan)
                    if (YL, T) in PATH_SET:
                        p = m.moduli_path(n, T, h=1e-3, order=6)
                        row["dM_path"] = p["M_U"] - p["M_R"]
                        row["rel_Schur_path"] = abs(row["dM_path"] - o["dM"]) / abs(o["dM"])
                    rows.append(row)
    save_csv(f"eos_audit_trapped_{model}.csv", rows, __file__,
             dict(model=model, N_MAP=list(N_MAP), YL=YL_TRAP, T=T_TRAP, jac="semi", YLmu=0.0))
    return model, time.time() - t0


def load(model):
    from ..provenance import RESULTS
    p = RESULTS / f"eos_audit_trapped_{model}.csv"
    rows = list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def summarise(models):
    from ..provenance import save_json
    S = {}
    allr = [r for m in models for r in load(m)]
    hi = [r for r in allr if r["n"] >= N0 - 1e-9]
    for reg in ("trapped", "trapped_mu"):
        rr = [r for r in hi if r["regime"] == reg]
        a = max(rr, key=lambda r: r["dM_over_MR"]); b = max(rr, key=lambda r: r["total_with_heat"])
        q2 = min((r for r in rr if abs(r["n_n0"] - 2) < 1e-6), key=lambda r: r["Qmin"] if r["dM"] > 0 else 1e99)
        q3 = min((r for r in rr if abs(r["n_n0"] - 3) < 1e-6), key=lambda r: r["Qmin"] if r["dM"] > 0 else 1e99)
        S[reg] = dict(max_dM_over_MR=a["dM_over_MR"], at=[a["model"], a["n_n0"], a["T"], a["YL"]],
                      Qmin_at_max=a["Qmin"],
                      max_total_with_heat=b["total_with_heat"], heat_at=[b["model"], b["n_n0"], b["T"], b["YL"]],
                      min_Q_2n0=q2["Qmin"], min_Q_2n0_at=[q2["model"], q2["T"], q2["YL"]],
                      min_Q_3n0=q3["Qmin"], min_Q_3n0_at=[q3["model"], q3["T"], q3["YL"]],
                      max_rel_Schur_AB=max(r["rel_Schur_AB"] for r in allr if r["regime"] == reg),
                      max_rel_Schur_path=float(np.nanmax([r["rel_Schur_path"] for r in allr if r["regime"] == reg])),
                      n_negative_dM=sum(1 for r in allr if r["regime"] == reg and r["dM"] < 0))
    tr = [r for r in allr if r["regime"] == "trapped" and r["dM_old_fd"] == r["dM_old_fd"]]
    S["old_fd_vs_semi_max_rel"] = max(abs(r["dM_old_fd"] - r["dM"]) / abs(r["dM"]) for r in tr)
    # muon flavour: ratio dM(trapped_mu)/dM(trapped) at same (model, YL, n, T), n >= n0
    idx = {(r["model"], r["YL"], r["n"], r["T"]): r for r in hi if r["regime"] == "trapped"}
    rat = [(r["dM"] / idx[k]["dM"], r["dM_over_MR"] - idx[k]["dM_over_MR"], k) for r in hi
           if r["regime"] == "trapped_mu" for k in [(r["model"], r["YL"], r["n"], r["T"])] if k in idx]
    S["muon_ratio_dM_min"] = min(x[0] for x in rat)
    S["muon_ratio_dM_median"] = float(np.median([x[0] for x in rat]))
    S["muon_ratio_dM_max"] = max(x[0] for x in rat)
    S["muon_increase_dMMR_max"] = max(x[1] for x in rat)
    S["schur_monotone_violations"] = sum(1 for r in allr if r["regime"] == "trapped_mu"
                                         and r["dM"] < max(r["dM_ch0"], r["dM_ch1"]) * (1 - 1e-9))
    save_json("eos_audit_trapped_summary.json", S, __file__, dict(models=list(models), n_ge=N0))
    print(json.dumps(S, indent=1, default=float))
    return S


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    models = args or list(ANALYTIC_ADMISSIBLE)
    if "--summary-only" not in sys.argv:
        with Pool(min(len(models), int(os.environ.get("VIA1_NPROC", "11")))) as p:
            for mod, dt in p.imap_unordered(run_model, models):
                print(mod, "done", round(dt), "s", flush=True)
    summarise(list(ANALYTIC_ADMISSIBLE) if not args else models)
