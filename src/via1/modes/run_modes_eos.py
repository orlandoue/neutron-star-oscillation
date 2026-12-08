"""Phase 4.2-4.3: mode-level ceilings along cold beta-equilibrium sequences for several EoS.

For each EoS and central density: TOV star; radial fundamental F with frozen (Gamma_U) and
equilibrium (Gamma_R) modulus; relativistic-Cowling l=2 f-mode (frozen).  Outputs per star:
  fF_U, fF_R [kHz], omega_R0^2, B_R (first-order bound, equilibrium eigenfunction),
  B_rig = q_max (1 + G_*/omega_R0^2) (rigorous radial ceiling on Im w^2/Re w^2),
  ff_U [kHz], Bf_U (Cowling f-mode estimate, frozen eigenfunction), Fc for both.
Q_min = 1/bound.  Usage: python -m via1.modes.run_modes_eos [--quick]
"""
from __future__ import annotations

import sys
import numpy as np

from via1.eos.tables import cold_table
from via1.modes.core import TabulatedEoS, MEVFM3_TO_KM2, MSUN_KM, freq_kHz
from via1.modes.fast import (Background, make_star, radial_shoot, cowling_shoot, real_roots,
                             radial_integrals, cowling_integrals)
from via1.modes.run_dissipative_test import radial_gravity_ratio
from via1.provenance import save_csv

MODELS = ["SLy4", "SLy4_L76", "SLy4_L106", "IUFSU", "DD2", "FSU2", "NL3", "SFHo_tab", "DD2_tab"]


def star_row(name, eos, t, nc, N=2001):
    Pc = np.interp(nc, t["n"], t["P"]) * MEVFM3_TO_KM2
    st = make_star(eos, Pc, npts=N, P_stop_rel=None)
    bg = Background(st)
    R = st.R
    row = dict(model=name, nc_fm3=nc, M=st.M / MSUN_KM, R_km=R)
    gr = np.linspace(0.02 / R, 1.2 / R, 160)
    rU = real_roots(lambda w: radial_shoot(bg, w, "U"), gr)
    rR = real_roots(lambda w: radial_shoot(bg, w, "R"), gr)
    qmax = float(np.max((st.MU - st.MR) / (2 * np.sqrt(st.MU * st.MR))))
    row.update(q_max=qmax, Qmin_local=1 / qmax)
    if rU and rR:
        wU, wR = rU[0], rR[0]
        BR = radial_integrals(bg, wR, "R")
        BU = radial_integrals(bg, wU, "U")
        Gs = radial_gravity_ratio(bg)
        row.update(fF_U=freq_kHz(wU), fF_R=freq_kHz(wR), BF_R=BR["Qinv_bound"], BF_U=BU["Qinv_bound"],
                   FcF_R=BR["Fc"], Brig=qmax * (1 + Gs / wR**2), Gstar_over_w2=Gs / wR**2)
    gc = np.linspace(0.3 / R, 1.0 / R, 120)
    rf = real_roots(lambda w: cowling_shoot(bg, w, 2, "U"), gc)
    if rf:
        Bf = cowling_integrals(bg, rf[0], 2, "U")
        row.update(ff_U=freq_kHz(rf[0]), Bf_U=Bf["Qinv_bound"], Fcf_U=Bf["Fc"])
    return row


def run(quick=False):
    rows = []
    models = MODELS[:2] if quick else MODELS
    for name in models:
        try:
            t = cold_table(name)
        except Exception as e:  # missing tabulated EoS etc.
            print(f"skip {name}: {e}", flush=True)
            continue
        eos = TabulatedEoS.from_MeVfm3(t["P"], t["eps"], t["M_U"], t["M_R"], name=name, P_surf=t["P"][0] * 1.0001)
        ncs = np.geomspace(0.25, 1.4, 6 if quick else 14)
        for nc in ncs:
            if nc > t["n"][-1]:
                continue
            try:
                row = star_row(name, eos, t, nc)
            except Exception as e:
                print(f"fail {name} nc={nc:.3f}: {e}", flush=True)
                continue
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            save_csv("modes_eos_sequences.csv", rows, __file__, dict(models=models, quick=quick))
    return rows


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
