"""full-GR l=2 f-mode (Lindblom-Detweiler + Zerilli QNM), validation and
realistic-EoS survey with Cowling-bias quantification.

Parts
  validate : Gamma=2, K=100, rho_c=1.28e-3 polytrope (M=1.400 Msun): f, tau versus the literature
             (Rosofsky et al. PRD 99, 084024 (2019), arXiv:1812.06126: linear theory 1.579 kHz, 298 ms;
             Baiotti et al. PRD 79, 024002 (2009), arXiv:0808.4002: 1583.7 Hz, 0.268 s from a 1D
             perturbative time-domain code), grid and exterior convergence; Love number.
  survey   : SLy4, DD2, FSU2, NL3, SLy4_L106 at M = 1.4, 1.6, 1.8, 2.0 Msun (if < 0.99 M_max) and 0.99 M_max.
             Per star (equilibrium modulus M_R, the survey convention; frozen M_U frequency also given):
             full-GR QNM (f, tau), eigenfunction, F_c, ceiling estimate B = (1/2) D/(Re w^2 K_fl) with the
             fluid kinetic energy at infinity K_fl, the first-order energy-normalisation check R_E
             (see below), Lambda, the universal relations of Chan et al. (2014) and Andersson & Kokkotas
             (1998), and the relativistic-Cowling values on the same star.
  energy normalisation check: with M = M_R + i delta Delta M (delta = 0.05, 0.025), the exact
             first-order shift Im(w^2(delta) - w^2(0)) is compared with the energy-based prediction
             delta * D/K_fl (D = int e^{(lam+nu)/2} Delta M |theta|^2 r^2 dr); R_E = measured/predicted.
             R_E = 1 would mean the fluid kinetic energy at infinity is the exact normaliser; the
             corrected ceiling is B_eff = R_E B (first order in Delta M, exact otherwise).
Outputs: results/modes_audit_fullgr_validation.csv, results/modes_audit_fullgr_fmode.csv
Usage: python -m via1.modes.run_fullgr_fmode [validate|survey|all]
"""
from __future__ import annotations

import sys
import numpy as np

from via1.modes.core import PolytropeEoS, MSUN_KM, freq_kHz, C_KM_S
from via1.modes.fast import Background, make_star, cowling_shoot, real_roots, cowling_integrals
from via1.modes.fullgr import (FullGRPolar, find_fmode, secant, tidal_love, chan2014_Momega, ak98_fkHz)
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nc_for_mass
from via1.provenance import save_csv

RHOC = 1.28e-3 / MSUN_KM**2
MODELS = ["SLy4", "DD2", "FSU2", "NL3", "SLy4_L106"]
MASSES = [1.4, 1.6, 1.8, 2.0]


def tau_s(w):
    return 1.0 / (w.imag * C_KM_S)


def ak98_tau_s(M, R):
    Mb, Rb = M / 1.4, R / 10
    return 1.0 / (Mb**3 / Rb**4 * (22.85 - 14.65 * Mb / Rb))


def nodes(x):
    x = np.real(x)
    x = x[np.abs(x) > 1e-6 * np.max(np.abs(x))]
    return int(np.sum(np.sign(x[1:]) != np.sign(x[:-1])))


def response_ratio(p, w0, D, Kfl, deltas=(0.05, 0.025)):
    """R_E from the exact first-order response to an imaginary modulus perturbation."""
    bg = p.bg
    out = []
    for d in deltas:
        mod = lambda b, w, d=d: np.repeat((bg.MR + 1j * d * (bg.MU - bg.MR))[:, None], len(np.atleast_1d(w)), axis=1)
        w1, _ = secant(lambda x: p.ain(x, mod), w0, w0 * (1 + 1e-5) + 1e-6j * w0)
        meas = (w1**2 - w0**2).imag
        out.append(meas / (d * D / Kfl))
    # Richardson (linear in delta): R(0) = 2 R(d/2) - R(d)
    return out, 2 * out[1] - out[0]


def star_fmode(st, label, cowling=True, response=True):
    p = FullGRPolar(st)
    R, M = st.R, st.M
    row = dict(label=label, M=M / MSUN_KM, R_km=R, C=M / R)
    for lab in ("R", "U"):
        w, res = find_fmode(p, lab)
        row[f"f_GR_{lab}"] = freq_kHz(w.real)
        row[f"tau_GR_{lab}_s"] = tau_s(w)
        row[f"res_{lab}"] = res
        if lab == "R":
            wR = w
    ef = p.eigenfunction(wR, "R")
    I = p.mode_integrals(wR, ef, "R")
    row.update(nodes_W=nodes(ef["W"]), Fc_GR=I["Fc"], B_GR=I["B"], Qmin_GR=1 / I["B"] if I["B"] > 0 else np.inf,
               B_tan_GR=I["B_tan"], Kfl=I["Kfl"], D=I["D"])
    # table-consistency diagnostic: background dP/deps versus tabulated M_R/(eps+P)
    nd = ef["nodes"]
    Mb = p.bg.h * np.gradient(st.P, st.eps)
    mis = np.abs(Mb / st.MR - 1)
    core = st.P > 1e-3 * st.P[0]
    row["max_mismatch_MR_core"] = float(np.max(mis[core]))
    dD = I["wD"] * (p.bg.MU - p.bg.MR)[nd]
    sel = mis[nd] > 0.1
    row["D_frac_mismatch_gt10pc"] = float(np.trapezoid(np.where(sel, dD, 0), ef["r"]) / I["D"]) if I["D"] > 0 else 0.0
    if response and I["D"] > 0:
        Rs, R0 = response_ratio(p, wR, I["D"], I["Kfl"])
        row.update(R_E_d05=float(np.real(Rs[0])), R_E_d025=float(np.real(Rs[1])),
                   R_E=float(np.real(R0)), B_GR_eff=float(np.real(R0)) * I["B"])
    lv = tidal_love(st)
    row.update(k2=lv["k2"], Lambda=lv["Lambda"], Momega_GR=M * wR.real, Momega_Chan14=chan2014_Momega(lv["Lambda"]),
               f_AK98=ak98_fkHz(M / MSUN_KM, R), tau_AK98_s=ak98_tau_s(M / MSUN_KM, R))
    row["dev_Chan14"] = row["Momega_GR"] / row["Momega_Chan14"] - 1
    row["dev_AK98"] = row["f_GR_R"] / row["f_AK98"] - 1
    if cowling:
        bg = Background(st)
        rc = real_roots(lambda w: cowling_shoot(bg, w, 2, "R"), np.linspace(0.3 / R, 1.2 / R, 120))
        if rc:
            c = cowling_integrals(bg, rc[0], 2, "R")
            row.update(f_Cow_R=freq_kHz(rc[0]), Fc_Cow=c["Fc"], B_Cow=c["Qinv_bound"],
                       w2_ratio_Cow_GR=(rc[0] / wR.real) ** 2, Fc_ratio_Cow_GR=c["Fc"] / I["Fc"],
                       B_ratio_Cow_GR=c["Qinv_bound"] / I["B"] if I["B"] > 0 else np.nan)
    return row, p, wR, ef


def validate():
    rows = []
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2)
    for N in (2001, 4001):
        st = make_star(eos, eos.K * RHOC**2, npts=N)
        p = FullGRPolar(st)
        w, res = find_fmode(p, "U")
        lv = tidal_love(st)
        rows.append(dict(case=f"N={N}", N=N, nzer=p.nzer, rfar_fac=p.rfar_fac, nser=p.nser,
                         M=st.M / MSUN_KM, R_km=st.R, f_kHz=freq_kHz(w.real), tau_s=tau_s(w), res=res,
                         k2=lv["k2"], Lambda=lv["Lambda"], Momega=st.M * w.real,
                         Momega_Chan14=chan2014_Momega(lv["Lambda"]), f_AK98=ak98_fkHz(st.M / MSUN_KM, st.R),
                         f_lit_Rosofsky19=1.579, tau_lit_Rosofsky19=0.298, f_lit_Baiotti09=1.5837,
                         tau_lit_Baiotti09=0.268))
        print(rows[-1], flush=True)
    st = make_star(eos, eos.K * RHOC**2, npts=2001)
    w0 = None
    for kw in (dict(nzer=4000), dict(rfar_fac=120.0), dict(nser=24, rfar_fac=30.0)):
        p = FullGRPolar(st, **kw)
        w, res = find_fmode(p, "U")
        rows.append(dict(case="exterior " + str(kw), N=2001, nzer=p.nzer, rfar_fac=p.rfar_fac, nser=p.nser,
                         M=st.M / MSUN_KM, R_km=st.R, f_kHz=freq_kHz(w.real), tau_s=tau_s(w), res=res))
        print(rows[-1], flush=True)
    # Cowling on the same star, and Newtonian-limit check of k2 (n=1: (15 - pi^2)/(2 pi^2))
    bg = Background(st)
    rc = real_roots(lambda w: cowling_shoot(bg, w, 2, "U"), np.linspace(0.3 / st.R, 0.9 / st.R, 80))
    rows.append(dict(case="cowling_same_star", f_kHz=freq_kHz(rc[0])))
    pts = []
    for rcN in (1e-5, 3e-5):
        stN = make_star(eos, eos.K * (rcN / MSUN_KM**2) ** 2, npts=2001)
        pts.append((stN.M / stN.R, tidal_love(stN)["k2"]))
    (c1, k1), (c2, k2) = pts
    rows.append(dict(case="k2_newtonian_limit_extrap", k2=k1 - c1 * (k2 - k1) / (c2 - c1), C=0.0,
                     k2_exact_newton=(15 - np.pi**2) / (2 * np.pi**2)))
    # weak-field limit of the energy-normalisation ratio R_E (expected -> 1 as C -> 0)
    for rcw in (2e-5, 1e-4, 4e-4, 1.28e-3):
        epsw = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2, dM_frac=0.05)
        stw = make_star(epsw, epsw.K * (rcw / MSUN_KM**2) ** 2, npts=2001)
        pw = FullGRPolar(stw)
        ww, _ = find_fmode(pw, "R")
        I = pw.mode_integrals(ww, None, "R")
        Rs, R0 = response_ratio(pw, ww, I["D"], I["Kfl"])
        rows.append(dict(case=f"R_E_weak_field rho_c={rcw}", C=stw.M / stw.R, f_kHz=freq_kHz(ww.real),
                         R_E=float(np.real(R0)), Fc=I["Fc"]))
        print(rows[-1], flush=True)
    print(rows[-2:], flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "case", k))
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    save_csv("modes_audit_fullgr_validation.csv", rows, __file__, dict(rho_c=1.28e-3, K=100, Gamma=2))
    return rows


def survey(models=MODELS):
    rows = []
    for name in models:
        t, eos = load_eos(name)
        nc_max, Mmax = find_mmax(t, eos)
        targets = [(f"{m:.1f}", m) for m in MASSES if m < 0.99 * Mmax] + [("0.99Mmax", 0.99 * Mmax)]
        for lab, Mt in targets:
            nc = nc_for_mass(t, eos, Mt, nc_max)
            st = star_nc(t, eos, nc, 2001)
            row, *_ = star_fmode(st, lab)
            row = dict(model=name, target=lab, nc_fm3=nc, Mmax=Mmax, **row)
            rows.append(row)
            print({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            keys = list(rows[0].keys()) + sorted({k for r in rows for k in r} - set(rows[0].keys()))
            save_csv("modes_audit_fullgr_fmode.csv", [{k: r.get(k, "") for k in keys} for r in rows], __file__,
                     dict(models=list(models), masses=MASSES, N=2001))
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("validate", "all"):
        validate()
    if what in ("survey", "all"):
        survey()
