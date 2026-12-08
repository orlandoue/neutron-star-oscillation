"""clean cold-sequence table with node-counted mode identification and
explicit stable/unstable-branch bookkeeping, plus the turning-point check omega^2_{F,R} -> 0 at M_max.

For each EoS: TOV sequence on the same central densities as results/modes_eos_sequences.csv plus a
refinement around n_c(M_max).  Radial eigenvalues are found in sigma = omega^2 (negative values
allowed, so that unstable F modes are not silently lost) for the equilibrium (M_R) and frozen (M_U)
moduli; each root is labelled by the number of nodes of xi = Delta r/r (F: 0, H1: 1).
Columns: branch = "stable" if dM/dn_c > 0 (centred difference) else "unstable";
         keep = stable AND F identified with 0 nodes AND omega^2_{F,R} > 0.
Turning point: n_c where omega^2_{F,R} = 0 (brentq) versus n_c(M_max) (bounded maximisation).
Outputs: results/modes_audit_sequences.csv, results/modes_audit_turning_point.csv
"""
from __future__ import annotations

import sys
import numpy as np
from scipy.optimize import brentq

from via1.modes.core import MSUN_KM, freq_kHz
from via1.modes.fast import Background, radial_shoot, radial_integrals, cowling_shoot, real_roots, cowling_integrals
from via1.modes.run_dissipative_test import radial_gravity_ratio
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nodes, eig
from via1.provenance import save_csv

MODELS = ["SLy4", "SLy4_L76", "SLy4_L106", "IUFSU", "DD2", "FSU2", "NL3", "SFHo_tab", "DD2_tab"]


def sigma_roots(bg, mod, R, nmax=2):
    """Lowest nmax roots in sigma = omega^2 of the radial problem (real modulus)."""
    sg = np.concatenate([np.linspace(-1.0 / R**2, 0, 41)[:-1], np.linspace(0, (3.0 / R) ** 2, 400)[1:]])
    f = lambda s: np.real(radial_shoot(bg, np.sqrt(np.asarray(s, dtype=complex)), mod))
    v = f(sg)
    out = []
    for i in range(len(sg) - 1):
        if np.isfinite(v[i]) and np.isfinite(v[i + 1]) and v[i] * v[i + 1] < 0:
            out.append(brentq(lambda s: float(f(np.array([s]))[0]), sg[i], sg[i + 1], xtol=1e-16, rtol=1e-12))
            if len(out) == nmax:
                break
    return out


def row_for(name, t, eos, nc, N=2001):
    st = star_nc(t, eos, nc, N)
    bg = Background(st)
    R = st.R
    row = dict(model=name, nc_fm3=nc, M=st.M / MSUN_KM, R_km=R)
    qmax = float(np.max((st.MU - st.MR) / (2 * np.sqrt(st.MU * st.MR))))
    row.update(q_max=qmax)
    for lab in ("R", "U"):
        sr = sigma_roots(bg, lab, R)
        for k, s in enumerate(sr[:2]):
            w = np.sqrt(complex(s))
            nd = nodes(eig(bg, w, lab)[1])
            row[f"sigma{k}_{lab}"] = s * R**2      # omega^2 R^2 (dimensionless, c=1)
            row[f"nodes{k}_{lab}"] = nd
    sF = row.get("sigma0_R", np.nan)
    if np.isfinite(sF) and sF > 0 and row.get("nodes0_R") == 0:
        wR = np.sqrt(sF) / R
        BR = radial_integrals(bg, wR, "R")
        Gs = radial_gravity_ratio(bg)
        row.update(fF_R=freq_kHz(wR), BF_R=BR["Qinv_bound"], FcF_R=BR["Fc"],
                   Brig=qmax * (1 + Gs / wR**2), Gstar_over_w2=Gs / wR**2)
    sU = row.get("sigma0_U", np.nan)
    if np.isfinite(sU) and sU > 0:
        row["fF_U"] = freq_kHz(np.sqrt(sU) / R)
    if np.isfinite(row.get("sigma1_R", np.nan)) and row["sigma1_R"] > 0:
        row["fH1_R"] = freq_kHz(np.sqrt(row["sigma1_R"]) / R)
    return row


COLS = ["model", "nc_fm3", "M", "R_km", "branch", "keep", "q_max", "sigma0_R", "nodes0_R", "sigma1_R", "nodes1_R",
        "sigma0_U", "nodes0_U", "sigma1_U", "nodes1_U", "fF_R", "fF_U", "fH1_R", "BF_R", "FcF_R", "Brig",
        "Gstar_over_w2"]


def run(quick=False):
    rows, tp = [], []
    for name in (MODELS[:1] if quick else MODELS):
        try:
            t, eos = load_eos(name)
        except Exception as e:
            print("skip", name, e, flush=True)
            continue
        nc_max, Mmax = find_mmax(t, eos)
        ncs = list(np.geomspace(0.25, 1.4, 6 if quick else 14))
        ncs += list(nc_max * np.array([0.9, 0.95, 0.98, 0.99, 1.0, 1.01, 1.02, 1.05]))
        ncs = sorted(x for x in set(ncs) if x <= t["n"][-1])
        seq = []
        for nc in ncs:
            r_ = row_for(name, t, eos, nc)
            seq.append(r_)
        Ms = np.array([r_["M"] for r_ in seq])
        nn = np.array(ncs)
        for i, r_ in enumerate(seq):
            # stability from the exact maximum location (robust to the uneven grid)
            r_["branch"] = "stable" if r_["nc_fm3"] < nc_max * (1 - 1e-9) else "unstable"
            r_["keep"] = bool(r_["branch"] == "stable" and r_.get("nodes0_R") == 0 and r_.get("sigma0_R", -1) > 0)
            rows.append({k: r_.get(k, np.nan) for k in COLS})
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()
                   if k in ("model", "nc_fm3", "M", "branch", "keep", "sigma0_R", "nodes0_R", "sigma1_R", "nodes1_R")},
                  flush=True)
        # turning point: sigma_F,R(nc) = 0
        def sF(nc):
            st = star_nc(t, eos, nc, 2001)
            bg = Background(st)
            s = sigma_roots(bg, "R", st.R, nmax=1)
            return s[0] * st.R**2 if s else np.nan
        try:
            nc0 = brentq(sF, nc_max * 0.97, nc_max * 1.03, xtol=1e-6)
            M0 = star_nc(t, eos, nc0, 2001).M / MSUN_KM
        except Exception as e:
            nc0, M0 = np.nan, np.nan
            print("turning point root failed", name, e, flush=True)
        tp.append(dict(model=name, nc_Mmax=nc_max, Mmax=Mmax, nc_sigma0=nc0, M_sigma0=M0,
                       rel_dnc=(nc0 - nc_max) / nc_max, rel_dM=(M0 - Mmax) / Mmax))
        print("TP", tp[-1], flush=True)
        save_csv("modes_audit_sequences%s.csv" % ("_quick" if quick else ""), rows, __file__, dict(quick=quick))
        save_csv("modes_audit_turning_point%s.csv" % ("_quick" if quick else ""), tp, __file__, dict(quick=quick))
    return rows, tp


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
