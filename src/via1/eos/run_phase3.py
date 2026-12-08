"""Phase 3 production driver (one model per process; run several in parallel).

    python -m via1.eos.run_phase3 <model> [--no-hot] [--no-trapped]

Writes (all with provenance via via1.provenance):
    results/eos_tab_cold_npemu_<model>.csv     cold beta-eq table (API cache, also npe version)
    results/eos_map_<model>.csv                Delta M / M_R, Q_min maps: cold, transparent T=1,3,5,10 MeV
                                               (isentropic + isothermal), trapped Y_L=0.1-0.4, T=10-50 MeV
    results/eos_valid_<model>.json             saturation properties, M_max, causality, R_1.4
"""
from __future__ import annotations
import sys, time, json
import numpy as np
from .constants import N0
from .tables import cold_table, tov_sequence, get_matter, get_nucleons, TABULATED, hot_table, trapped_table
from .saturation import saturation
from ..provenance import save_csv, save_json

N_MAP = N0 * np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
T_TRANSP = [1.0, 3.0, 5.0, 10.0]
YL_TRAP = [0.1, 0.2, 0.3, 0.4]
T_TRAP = [10.0, 20.0, 30.0, 50.0]


def row(model, regime, YL, o):
    Y = np.atleast_1d(o["Y"])
    return dict(model=model, regime=regime, YL=YL if YL is not None else np.nan, n=o["n"], n_n0=o["n"] / N0,
                T=o["T"], sbar=o["sbar"], Ye=Y[0], Ymu=o.get("Ymu", 0.0), Ynu=o.get("Ynu", 0.0), Yp=o["Yp"],
                eps=o["eps"], P=o["P"], M_U=o["M_U"], M_R=o["M_R"], dM=o["dM"], dM_AB=o["dM_AB"],
                dM_ch0=o["dM_ch0"], dM_ch1=o.get("dM_ch1", 0.0), A0=o["A"][0], B00=o["B"][0, 0],
                dM_over_MR=o["dM"] / o["M_R"], Qmin=o["Qmin"], M_U_T=o["M_U_T"], M_R_T=o["M_R_T"],
                dM_T=o["dM_T"], dMT_over_MRT=o["dM_T"] / o["M_R_T"],
                Qmin_T=(2 * np.sqrt(o["M_R_T"] * o["M_U_T"]) / o["dM_T"]) if o["dM_T"] > 0 else np.inf)


def run(model, hot=True, trapped=True):
    t0 = time.time()
    script = __file__
    valid = dict(model=model)
    if model not in TABULATED:
        valid["saturation"] = saturation(get_nucleons(model), (0.13, 0.175))
    # cold tables (API) + TOV
    tc = cold_table(model, muons=model not in TABULATED, use_cache=False, script=script)
    if model not in TABULATED:
        cold_table(model, muons=False, use_cache=False, script=script)
    sq = tov_sequence(tc, npc=48)
    core = tc["region"] == 1
    acaus = tc["n"][core][tc["cU2"][core] > 1.0]
    valid.update(Mmax=sq["Mmax"], nc_Mmax=sq["nc_max"], Mmax_at_table_edge=bool(sq["Mmax_at_edge"]),
                 R14=float(np.interp(1.4, sq["M"][:np.argmax(sq["M"]) + 1], sq["R"][:np.argmax(sq["M"]) + 1])),
                 n_acausal_U=float(acaus.min()) if len(acaus) else None,
                 causal_up_to_Mmax=bool(len(acaus) == 0 or acaus.min() > sq["nc_max"]),
                 glue_n=float(tc["glue_n"]), glue_eps_jump=float(tc["glue_eps_jump"]))
    save_json(f"eos_valid_{model}.json", valid, script, dict(model=model))
    print(model, "cold+TOV done", round(time.time() - t0), "s", valid.get("Mmax"), flush=True)

    rows = []
    reg = "npemu" if model not in TABULATED else "npe"
    m = get_matter(model, reg)
    for n in N_MAP:
        rows.append(row(model, "cold_" + reg, None, m.moduli(float(n), 0.0)))
    if model not in TABULATED:
        me = get_matter(model, "npe")
        for n in N_MAP:
            rows.append(row(model, "cold_npe", None, me.moduli(float(n), 0.0)))
    if hot:
        for T in T_TRANSP:
            Y0 = None
            for n in N_MAP:
                Y = m.equilibrium_T(float(n), T, Y0=Y0) if model not in TABULATED else None
                o = m.moduli(float(n), T, Y=Y)
                Y0 = o["Y"]
                rows.append(row(model, "transparent_" + reg, None, o))
            print(model, "T", T, round(time.time() - t0), "s", flush=True)
    if trapped:
        for YL in YL_TRAP:
            mt = get_matter(model, "trapped", YL)
            for T in T_TRAP:
                for n in N_MAP:
                    rows.append(row(model, "trapped", YL, mt.moduli(float(n), T)))
            print(model, "YL", YL, round(time.time() - t0), "s", flush=True)
    save_csv(f"eos_map_{model}.csv", rows, script, dict(model=model, N_MAP=list(N_MAP), T_TRANSP=T_TRANSP,
                                                         YL_TRAP=YL_TRAP, T_TRAP=T_TRAP))
    print(model, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    run(args[0], hot="--no-hot" not in args, trapped="--no-trapped" not in args)
