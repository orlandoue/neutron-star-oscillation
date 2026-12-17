"""back-reaction and harmonic generation in a self-consistent oscillator.

Scans (law, lam*A, Delta M/M_U, gamma/omega_U, drive frequency) for
  (a) free ring-down from a relaxed static deformation (per-cycle diagnostics), and
  (b) periodically driven steady states (Newton shooting).
By the scaling q -> q/A the model depends on the amplitude only through lam*A (and, for the
homogeneous laws |u|^k, through gamma*A^(k-1)); A = 1 is used and lam is scanned.
Every task has a wall-clock cap; a task that hits it is recorded with status 'timeout' (not dropped).
Results are checkpointed after every finished task.

Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_rev3_backreaction [nproc] [ring|driven|summary|all]
Outputs: results/bounds_rev3_backreaction_ringdown.csv, results/bounds_rev3_backreaction_driven.csv,
         results/bounds_rev3_backreaction_summary.json
"""
from __future__ import annotations

import csv
import sys
import time
from multiprocessing import Pool

import numpy as np

from via1.provenance import save_csv, save_json, RESULTS
from via1.bounds.backreaction import Model, periodic_orbit, fourier_diag, eta_bound, ringdown

LAWS = [("linear", 1.0, 1.0), ("quintic", 3.0, 1.0), ("quintic", 30.0, 1.0), ("quintic", 100.0, 1.0),
        ("exp", 2.0, 1.0), ("exp", 8.0, 1.0), ("pow", 1.0, 3.0), ("pow", 1.0, 0.5)]
DMS = [0.01, 0.15, 0.5, 0.9]                       # Delta M / M_U (0.9 <=> Delta M / M_R = 9)
GAMMAS = [0.03, 0.3, 1.0, 3.0, 30.0]               # gamma / omega_U: off-resonance (slow, fast) and resonance
CAP_RING, CAP_DRIVEN = 90.0, 150.0                 # wall-clock caps per task [s]


def omegas(dM):
    wR = np.sqrt(1 - dM)
    return [("wR/2", wR / 2), ("wU/2", 0.5), ("wR", wR), ("wU", 1.0)]


def driven_task(args):
    (law, lam, k), dM, g, (oname, Om) = args
    m = Model(dM, g, law, lam=lam, k=k, Om=Om)
    Mw = m.MR + dM * 1j * Om / (g + 1j * Om)
    m.f = abs(Mw - Om ** 2)                     # the linear law would respond with amplitude A = 1
    row = {"law": law, "lam": lam, "k": k, "dM_over_MU": dM, "gamma": g, "Omega_name": oname, "Omega": Om, "f": m.f}
    t0 = time.time()
    m.deadline = t0 + CAP_DRIVEN
    eta, Hb = eta_bound(dM, Om)
    try:
        z0, ok, it = periodic_orbit(m)
        m.deadline = None
        d = fourier_diag(m, z0)
        row.update({"status": "ok" if ok else "not_converged", "newton_it": it})
        row.update({kk: float(v) for kk, v in d.items()})
    except TimeoutError:
        row.update({"status": "timeout"})
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:   # Newton step left the basin (overflow)
        row.update({"status": "error", "error": type(e).__name__})
    row.update({"eta": float(eta), "H_bound": float(Hb), "cpu_s": time.time() - t0})
    return row


def ring_task(args):
    (law, lam, k), dM, g = args
    m = Model(dM, g, law, lam=lam, k=k)
    m.deadline = time.time() + CAP_RING
    base = {"law": law, "lam": lam, "k": k, "dM_over_MU": dM, "gamma": g}
    try:
        rows, E0 = ringdown(m, ncyc=25)
    except TimeoutError:
        return [dict(base, status="timeout")]
    out = []
    for i, r in enumerate(rows):
        eps = np.nan
        if i + 1 < len(rows) and rows[i + 1]["E_start_over_E0"] > 0:
            eps = np.log(r["E_start_over_E0"] / rows[i + 1]["E_start_over_E0"]) / (4 * np.pi)
        ceps = 1.0 / (np.sqrt(1 + eps ** 2) - eps) if np.isfinite(eps) else np.nan
        row = dict(base, status="ok")
        row.update({kk: float(v) for kk, v in r.items()})
        row.update({"eps_cycle": float(eps), "c_eps": float(ceps)})
        out.append(row)
    if not out:
        out = [dict(base, status="no_cycle")]       # overdamped: no maximum of q after release
    return out


def _pad(rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    return [{k: r.get(k, "") for k in keys} for r in rows]


def _read_csv(name):
    with open(RESULTS / name) as fh:
        lines = [l for l in fh if not l.startswith("#")]
    rows = []
    for r in csv.DictReader(lines):
        out = {}
        for k, v in r.items():
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
        rows.append(out)
    return rows


def main(nproc=10, mode="all"):
    t0 = time.time()
    rparams = {"laws": LAWS, "dMs": DMS, "gammas": GAMMAS, "q0": 1.0, "ncyc": 25, "rtol": 1e-10, "cap_s": CAP_RING}
    dparams = {"laws": LAWS, "dMs": DMS, "gammas": GAMMAS, "A_target_linear": 1.0, "N_fft": 4096, "rtol": 1e-10,
               "cap_s": CAP_DRIVEN}
    with Pool(nproc) as pool:
        if mode in ("all", "ring"):
            rtasks = [(L, dM, g) for L in LAWS for dM in DMS for g in GAMMAS]
            rring = []
            for i, lst in enumerate(pool.imap_unordered(ring_task, rtasks, chunksize=1)):
                rring.extend(lst)
                save_csv("bounds_rev3_backreaction_ringdown.csv", _pad(rring), __file__, rparams)
                print("ring", i + 1, "of", len(rtasks), round(time.time() - t0, 1), flush=True)
            print("ringdown done", time.time() - t0, flush=True)
        if mode in ("all", "driven"):
            dtasks = [(L, dM, g, o) for L in LAWS for dM in DMS for g in GAMMAS for o in omegas(dM)]
            rdrv = []
            if (RESULTS / "bounds_rev3_backreaction_driven.csv").exists():      # resume from checkpoint
                rdrv = [r for r in _read_csv("bounds_rev3_backreaction_driven.csv") if r["status"] == "ok"
                        or r["status"] in ("not_converged", "timeout", "error")]
                done = {(r["law"], float(r["lam"]), float(r["k"]), float(r["dM_over_MU"]), float(r["gamma"]),
                         r["Omega_name"]) for r in rdrv}
                dtasks = [t for t in dtasks if (t[0][0], t[0][1], t[0][2], t[1], t[2], t[3][0]) not in done]
                print("resuming:", len(rdrv), "done,", len(dtasks), "to do", flush=True)
            for i, r in enumerate(pool.imap_unordered(driven_task, dtasks, chunksize=1)):
                rdrv.append(r)
                save_csv("bounds_rev3_backreaction_driven.csv", _pad(rdrv), __file__, dparams)
                print("driven", i + 1, "of", len(dtasks), r.get("status"), round(time.time() - t0, 1), flush=True)
            print("driven done", time.time() - t0, flush=True)
    if mode in ("all", "summary"):
        rring = _read_csv("bounds_rev3_backreaction_ringdown.csv")
        rdrv = _read_csv("bounds_rev3_backreaction_driven.csv")
        summary = summarise(rdrv, rring)
        save_json("bounds_rev3_backreaction_summary.json", summary, __file__,
                  {"n_driven": len(rdrv), "n_ring_rows": len(rring)})
        for k, v in summary.items():
            print(k, ":", v)


def _mx(rows, key):
    return max(rows, key=lambda r: r[key]) if rows else None


def summarise(rdrv, rring):
    S = {}
    ok = [r for r in rdrv if r["status"] == "ok"]
    # a periodic orbit is accepted only if dissipated work = input work to 1e-6 (rejects runaway, unresolved orbits)
    conv = [r for r in ok if abs(r["W"] - r["W_input"]) <= 1e-6 * abs(r["W"])]
    S["driven_n_total"] = len(rdrv)
    S["driven_status_counts"] = {s: sum(r["status"] == s for r in rdrv) for s in ("ok", "not_converged", "timeout", "error")}
    S["driven_n_valid"] = len(conv)
    S["driven_rejected_energy_balance"] = [{k: r[k] for k in ("law", "lam", "dM_over_MU", "gamma", "Omega_name", "A1")}
                                           for r in ok if r not in conv]
    S["driven_nonok_by_law"] = {f"{l}:{lam}:{k}": sum(1 for r in rdrv if r["status"] != "ok" and r["law"] == l
                                                       and r["lam"] == lam and r["k"] == k) for (l, lam, k) in LAWS}
    S["driven_max_ratio_sphere"] = max(r["ratio_sphere"] for r in conv)
    S["driven_max_energy_balance_relerr"] = max(abs(r["W"] - r["W_input"]) / max(r["W"], 1e-300) for r in conv)
    keys = ("law", "lam", "dM_over_MU", "gamma", "Omega_name", "H", "A2_A1", "A3_A1", "ratio_lin1", "W_harm_frac",
            "lam_umax")
    for names, tag in [(("wR", "wU"), "resonant"), (("wR/2", "wU/2"), "subharmonic")]:
        c = [r for r in conv if r["Omega_name"] in names]
        S[f"{tag}_n"] = len(c)
        S[f"{tag}_max_ratio_lin1"] = {k: _mx(c, "ratio_lin1")[k] for k in keys}
        S[f"{tag}_max_H"] = {k: _mx(c, "H")[k] for k in keys}
        S[f"{tag}_max_abs_W_harm_frac"] = max(abs(r["W_harm_frac"]) for r in c)
        S[f"{tag}_max_lam_umax"] = max(r["lam_umax"] for r in c)
        for dM in DMS:
            cd = [r for r in c if r["dM_over_MU"] == dM]
            if cd:
                S[f"{tag}_dM{dM}"] = {"max_H": max(r["H"] for r in cd), "max_ratio_lin1": max(r["ratio_lin1"] for r in cd),
                                      "max_abs_W_harm_frac": max(abs(r["W_harm_frac"]) for r in cd),
                                      "max_A2_A1": max(r["A2_A1"] for r in cd), "max_A3_A1": max(r["A3_A1"] for r in cd)}
    okb = [r for r in conv if r["eta"] < 1]
    S["driven_n_eta_lt_1"] = len(okb)
    S["driven_H_le_Hbound_all"] = bool(all(r["H"] <= r["H_bound"] * (1 + 1e-9) for r in okb))
    S["driven_max_H_over_Hbound"] = max(r["H"] / r["H_bound"] for r in okb) if okb else None
    rr = [r for r in rring if r["status"] == "ok"]
    S["ring_status_counts"] = {s: sum(r["status"] == s for r in rring) for s in ("ok", "timeout", "no_cycle")}
    S["ring_n_cycles"] = len(rr)
    S["ring_max_ratio_window"] = max(r["ratio_window"] for r in rr)
    S["ring_max_ratio_sphere"] = {k: _mx(rr, "ratio_sphere")[k] for k in ("law", "lam", "dM_over_MU", "gamma", "cycle", "ratio_sphere", "eps_cycle")}
    rk = ("law", "lam", "dM_over_MU", "gamma", "cycle", "ratio_lin1", "H", "eps_cycle", "c_eps", "lam_umax")
    S["ring_max_ratio_lin1"] = {k: _mx(rr, "ratio_lin1")[k] for k in rk}
    cc = [r for r in rr if np.isfinite(r["c_eps"])]
    S["ring_max_ratio_lin1_over_c_eps"] = max(r["ratio_lin1"] / r["c_eps"] for r in cc)
    for dM in DMS:
        cd = [r for r in rr if r["dM_over_MU"] == dM]
        if cd:
            S[f"ring_dM{dM}"] = {"max_ratio_lin1": max(r["ratio_lin1"] for r in cd), "max_H": max(r["H"] for r in cd),
                                 "max_eps": float(np.nanmax([r["eps_cycle"] for r in cd])),
                                 "max_ratio_window": max(r["ratio_window"] for r in cd)}
    # regimes: first cycle (release transient) vs later cycles; H < 0.999 flags a drifting mean strain
    for dM in DMS:
        for tag, sel in (("cycle0", lambda r: r["cycle"] == 0), ("later", lambda r: r["cycle"] >= 1),
                         ("later_oscillatory", lambda r: r["cycle"] >= 1 and r["H"] >= 0.999)):
            cd = [r for r in rr if r["dM_over_MU"] == dM and sel(r)]
            if not cd:
                continue
            ce = [r for r in cd if np.isfinite(r["c_eps"])]
            nlc = [r for r in cd if r["lam_umax"] > 3]
            top = _mx(cd, "ratio_lin1")
            S[f"ring_dM{dM}_{tag}"] = {"n": len(cd), "max_ratio_lin1": top["ratio_lin1"],
                                       "argmax": {k: top[k] for k in ("law", "lam", "k", "gamma", "cycle", "eps_cycle", "H")},
                                       "max_ratio_lin1_over_c_eps": max(r["ratio_lin1"] / r["c_eps"] for r in ce) if ce else None,
                                       "max_H": max(r["H"] for r in cd), "n_nonlinear": len(nlc),
                                       "max_ratio_lin1_nonlinear": max(r["ratio_lin1"] for r in nlc) if nlc else None,
                                       "max_ratio_window": max(r["ratio_window"] for r in cd)}
    nl = [r for r in rr if r["lam_umax"] > 3]
    S["ring_nonlinear_cycles_n"] = len(nl)
    if nl:
        S["ring_nonlinear_max_ratio_lin1"] = {k: _mx(nl, "ratio_lin1")[k] for k in rk}
        S["ring_nonlinear_max_H"] = max(r["H"] for r in nl)
    return S


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10, sys.argv[2] if len(sys.argv) > 2 else "all")
