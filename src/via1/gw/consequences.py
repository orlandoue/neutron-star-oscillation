"""Phase 6.3-6.4: consequences of the bulk-viscous ceiling for the post-merger signal.

1. Lower bound on the bulk-viscous damping time of a mode, tau_visc >= Q_min/(pi f), using the
   mode-level ceilings of results/modes_eos_sequences.csv (radial F as proxy for the quasi-radial
   bounce; relativistic-Cowling l=2 f-mode as proxy for the m=2 bar / f2 peak).
2. Fisher information for a damped sinusoid h = A e^{-t/tau} cos(2 pi f t + phi) in white noise
   (locally flat PSD around f, a standard idealisation), normalised to the optimal SNR rho.
   Gives rho * sigma(Gamma)/Gamma as a function of Q = pi f tau, Gamma = 1/tau, and hence the SNR
   needed to resolve the maximal viscous contribution Delta Gamma = pi f / Q_min against a mode whose
   total damping is Gamma_tot.  No detector-specific SNR is asserted here.
3. "Sudden silence" check: Delta M / M_R needed for Q_local < 1 is 2(1+sqrt2) ~ 4.83 (exact, from
   Q_min,local = 2 sqrt(M_R M_U)/Delta M = 1  <=>  x^2 - 4x - 4 = 0 with x = Delta M/M_R).
"""
from __future__ import annotations

import csv
import numpy as np

from via1.provenance import save_csv, RESULTS


def fisher_sigma_gamma(Q, ncyc_win=None, npts=20000):
    """rho * sigma_Gamma / Gamma for a damped sinusoid with quality Q (white noise, 4 params)."""
    f = 1.0
    tau = Q / (np.pi * f)
    T = 12 * tau
    t = np.linspace(0, T, npts)
    dt = t[1] - t[0]
    phi = 0.3

    def h(p):
        A, ff, G, ph = p
        return A * np.exp(-G * t) * np.cos(2 * np.pi * ff * t + ph)
    p0 = np.array([1.0, f, 1 / tau, phi])
    eps = np.array([1e-6, 1e-7, 1e-7 / tau, 1e-6])
    D = []
    for i in range(4):
        dp = np.zeros(4); dp[i] = eps[i]
        D.append((h(p0 + dp) - h(p0 - dp)) / (2 * eps[i]))
    D = np.array(D)
    rho2 = np.sum(h(p0) ** 2) * dt
    F = D @ D.T * dt / rho2          # Fisher matrix per unit rho^2
    C = np.linalg.inv(F)
    return np.sqrt(C[2, 2]) / (1 / tau)


def read_modes():
    rows = []
    with open(RESULTS / "modes_eos_sequences.csv") as fh:
        for r in csv.DictReader(l for l in fh if not l.startswith("#")):
            rows.append({k: (float(v) if k != "model" and v not in ("", None) else v) for k, v in r.items()})
    return rows


def run():
    out = []
    # 2. Fisher scaling
    fisher = []
    for Q in (3, 10, 30, 100, 300):
        s = fisher_sigma_gamma(Q)
        fisher.append(dict(Q=Q, rho_sigmaGamma_over_Gamma=s))
        print(f"Q={Q}: rho*sigma_Gamma/Gamma = {s:.4f}")
    save_csv("gw_fisher_damped_sinusoid.csv", fisher, __file__, dict(noise="white", params="A,f,Gamma,phi"))
    s_typ = np.interp(30, [r["Q"] for r in fisher], [r["rho_sigmaGamma_over_Gamma"] for r in fisher])

    # 1. per-EoS ceilings for stars with 1.2 Msun <= M (cold, non-rotating proxies)
    rows = read_modes()
    # f-mode with EQUILIBRIUM eigenfunction (round-1 fix), keyed by (model, nc)
    fR = {}
    with open(RESULTS / "modes_eos_fmode_R.csv") as fh:
        for r in csv.DictReader(l for l in fh if not l.startswith("#")):
            fR[(r["model"], round(float(r["nc_fm3"]), 6))] = r
    models = sorted(set(r["model"] for r in rows) - {"IUFSU"})   # IUFSU: M_max < 2 Msun
    F2_REMNANT = (2.5, 3.5)    # kHz, typical post-merger f2 range used for tau = Q/(pi f) [convention]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        Ms = [r["M"] for r in rs]
        imax = int(np.argmax(Ms))
        rs = [r for r in rs[: imax + 1] if r["M"] >= 1.2]       # stable branch only, 1.2 Msun <= M <= M_max
        for r in rs:
            BF = r.get("BF_R"); Br = r.get("Brig")
            fF = r.get("fF_R")
            row = dict(model=m, M=r["M"], R_km=r["R_km"], near_Mmax=bool(r["M"] > 0.97 * Ms[imax]))
            if isinstance(BF, float) and BF > 0 and isinstance(fF, float):
                row.update(fF_kHz=fF, QF_first_order=1 / BF, QF_rigorous=1 / Br,
                           tauF_min_ms_firstorder_ownfreq=1e3 * (1 / BF) / (np.pi * fF * 1e3),
                           tauF_min_ms_rigorous_ownfreq=1e3 * (1 / Br) / (np.pi * fF * 1e3))
            k = (m, round(float(r["nc_fm3"]), 6))
            if k in fR and fR[k].get("Qf_R") not in (None, ""):
                Qf = float(fR[k]["Qf_R"]); ff = float(fR[k]["ff_R"])
                row.update(ff_kHz=ff, Qf_R=Qf, tauf_min_ms_at_f2lo=1e3 * Qf / (np.pi * F2_REMNANT[0] * 1e3),
                           tauf_min_ms_at_f2hi=1e3 * Qf / (np.pi * F2_REMNANT[1] * 1e3))
            out.append(row)
    save_csv("gw_consequences.csv", out, __file__,
             dict(Mmin=1.2, f2_remnant_kHz=F2_REMNANT, fmode="Cowling, equilibrium eigenfunction",
                  note="cold non-rotating proxies; stable branch only; IUFSU excluded"))

    # 3. sudden silence threshold
    x = 2 * (1 + np.sqrt(2))
    save_csv("gw_sudden_silence.csv", [dict(dM_over_MR_for_Qlocal_1=x)], __file__, {})
    print("Delta M/M_R needed for Q_local=1:", x)
    return out, fisher


if __name__ == "__main__":
    out, fisher = run()
    for r in out:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
