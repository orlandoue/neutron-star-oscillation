"""l=2 Cowling f-mode ceiling with the EQUILIBRIUM eigenfunction (M_R),
for the same stars as results/modes_eos_sequences.csv.  Also records the frozen-eigenfunction value
for comparison and the core-only q_max (n >= n_core, excluding sub-saturation layers).
Output: results/modes_eos_fmode_R.csv
"""
from __future__ import annotations

import csv
import numpy as np

from via1.eos.tables import cold_table
from via1.modes.core import TabulatedEoS, MEVFM3_TO_KM2, MSUN_KM, freq_kHz
from via1.modes.fast import Background, make_star, cowling_shoot, real_roots, cowling_integrals
from via1.provenance import save_csv, RESULTS

N_CORE = 0.16  # fm^-3: q_max restricted to n >= n0


def run():
    seq = list(csv.DictReader(l for l in open(RESULTS / "modes_eos_sequences.csv") if not l.startswith("#")))
    rows, tabs = [], {}
    for r in seq:
        m = r["model"]
        if m not in tabs:
            t = cold_table(m)
            tabs[m] = (t, TabulatedEoS.from_MeVfm3(t["P"], t["eps"], t["M_U"], t["M_R"], name=m,
                                                   P_surf=t["P"][0] * 1.0001))
        t, eos = tabs[m]
        nc = float(r["nc_fm3"])
        Pc = np.interp(nc, t["n"], t["P"]) * MEVFM3_TO_KM2
        st = make_star(eos, Pc, npts=2001, P_stop_rel=None)
        bg = Background(st)
        R = st.R
        g = np.linspace(0.3 / R, 1.0 / R, 120)
        out = dict(model=m, nc_fm3=nc, M=st.M / MSUN_KM)
        core = t["n"] >= N_CORE
        q = (t["M_U"] - t["M_R"]) / (2 * np.sqrt(t["M_U"] * t["M_R"]))
        nmask = core & (t["n"] <= nc)
        out["q_max_core"] = float(np.max(q[nmask])) if nmask.any() else np.nan
        for lab in ("R", "U"):
            rr = real_roots(lambda w: cowling_shoot(bg, w, 2, lab), g)
            if rr:
                b = cowling_integrals(bg, rr[0], 2, lab)
                out[f"ff_{lab}"] = freq_kHz(rr[0])
                out[f"Bf_{lab}"] = b["Qinv_bound"]
                out[f"Qf_{lab}"] = 1 / b["Qinv_bound"] if b["Qinv_bound"] > 0 else np.inf
                out[f"Fc_{lab}"] = b["Fc"]
        rows.append(out)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
        save_csv("modes_eos_fmode_R.csv", rows, __file__, dict(N_CORE=N_CORE))
    return rows


if __name__ == "__main__":
    run()
