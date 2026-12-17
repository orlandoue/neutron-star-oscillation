"""Rev4 (PRD editorial audit), mathematical-physics items.

  k2      Arb (python-flint) re-certification of Corollary cor:size: (ii) box Q in [1.6, 4.8], 0 < A <= 0.3;
          (iii) A*(Q) enclosures on the grid and the staircase; cross-check with the mpmath.iv certificate.
          -> results/rev4_math_k2_arb.json
  anharm  Prop. nlthermo(c) factor for the physical nucleonic EoSs (cold npe mu; T = 5 MeV isentropic)
          -> results/rev4_math_anharm.csv, results/rev4_math_anharm_summary.json
  scan    exact parameter ranges of the non-separable suprathermal scan (run_stategamma.py part B) and the
          largest departure delta mu/T actually reached on the optimal orbits -> results/rev4_math_scan_ranges.json

Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_rev4_math [k2|anharm|scan ...]
"""
from __future__ import annotations

import csv
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from via1.provenance import save_json, save_csv, RESULTS

PREC = 128
BOX = dict(qlo="1.6", qhi="4.8", Amax="0.3", nq0=1600, nz=300, K=30, rho=0.6, max_depth=8, Amin_report="0.05")
PHYSICAL = ["SLy4", "DD2", "FSU2", "FSU2wr_0.02", "FSU2wr_0.04", "FSU2wr_0.06", "NL3", "NL3wr_0.03", "NL3wr_0.06"]
STRESS = ["SLy4_L76", "SLy4_L106"]
DENS = [1.0, 2.0, 3.0]
AMPS = [0.1, 0.2, 0.3]


def _read_csv(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader([l for l in f if not l.startswith("#")]))


def part_k2():
    import flint
    from via1.bounds import k2_arb as ka
    from via1.bounds import k2_power as kp
    ka.set_prec(PREC)
    t0 = time.time()
    box = ka.certify_box_arb(**BOX)
    box["seconds"] = time.time() - t0
    print("box", box, flush=True)
    # (iii) A* on the grid: guesses from the mpmath route (results/bounds_audit_K2_Astar.csv)
    ast = []
    for r in _read_csv("bounds_audit_K2_Astar.csv"):
        q = r["q"]; a = float(r["Astar"])
        c = ka.certify_Astar_arb(q, a, delta=1e-8, delta1=2e-3)
        c["agrees_with_iv"] = bool(r["certified"] == "True") and c["ok"]
        ast.append(c)
        print("A*", c, flush=True)
    # staircase: same cells and A_upper as the mpmath.iv certificate
    st_iv = json.loads((RESULTS / "bounds_audit_K2_staircase.json").read_text())["data"]["cells"]
    stair = []
    for c in st_iv:
        qlo = f"{c['q_lo']:.1f}"; qhi = f"{c['q_hi']:.1f}"
        s = ka.certify_stair_cell_arb(qlo, qhi, c["A_upper"])
        s["iv_ok"] = c["ok"]
        stair.append(s)
        print("stair", s, flush=True)
    # independent cross-checks
    iv_box = json.loads((RESULTS / "bounds_audit_K2_certified.json").read_text())["data"]
    pts = []
    for q, A in [("1.6", "0.05"), ("1.6", "0.01"), ("1.6", "0.3"), ("2.8", "0.3"), ("3.2", "0.15"), ("4.8", "0.05"), ("4.8", "0.3")]:
        e = ka.K2_point_arb(q, A)
        import mpmath as mp
        with mp.workdps(40):
            m = kp.K2_mp(mp.mpf(q), mp.mpf(A), dps=40)       # adaptive quadrature, 40 digits
            ms = mp.nstr(m, 35)
        from flint import arb as _arb
        diff = abs(_arb(ms) - e)
        pts.append(dict(q=q, A=A, K2_arb=str(e), K2_mp_quad=ms, abs_diff_upper=ka._f_up(diff)))
    # same partition as the iv certificate for a like-for-like comparison
    box_iv_partition = ka.certify_box_arb(qlo="1.6", qhi="4.8", Amax="0.3", nq0=320, nz=60, K=30, rho=0.6)
    data = dict(
        library=dict(python_flint=flint.__version__, FLINT=ka.FLINT_VERSION, arb="Arb (merged into FLINT >= 3.0)",
                     precision_bits=PREC),
        domain=dict(Q=[BOX["qlo"], BOX["qhi"]], A=["0 (excluded; z=0 included in the enclosure)", BOX["Amax"]]),
        box=box, box_same_partition_as_iv=box_iv_partition,
        iv_certificate=dict(file="results/bounds_audit_K2_certified.json", min_P1_lower=iv_box["min_P1_lower"],
                            K2_lower=iv_box["K2_lower"], cells=iv_box["cells"], ok=iv_box["ok"]),
        Astar=ast, all_Astar_ok=all(c["ok"] for c in ast),
        staircase=stair, all_stair_ok=all(s["ok"] for s in stair),
        point_checks=pts,
        statement=("K2 < 1 for all Q in [1.6,4.8], 0 < A <= 0.3, with K2^2 <= 1 - kappa A^2, kappa >= kappa_lower; "
                   "K2 >= K2_lower on the same domain"))
    save_json("rev4_math_k2_arb.json", data, __file__, dict(BOX, prec=PREC))
    return data


def _anharm_task(args):
    name, nb, As, T = args
    from via1.eos.tables import get_matter
    from via1.bounds.anharm import analyse, N0
    m = get_matter(name, "npemu")
    kw = dict(nn=9, ny=5) if T == 0.0 else dict(nn=3, ny=3)
    try:
        o = analyse(m, nb * N0, As, T=T, **kw)
        o["model"] = name; o["status"] = "ok"; o["n_over_n0"] = nb
    except Exception as e:      # report, do not hide
        o = dict(model=name, n_over_n0=nb, A_s=As, T=T, status=f"error: {e!r}")
    print(o.get("model"), nb, As, T, o.get("F_e"), o.get("F_anh"), flush=True)
    return o


def part_anharm(T_list=(0.0, 5.0)):
    tasks = [(m, nb, As, T) for T in T_list for m in PHYSICAL + STRESS for nb in DENS for As in AMPS]
    with Pool(10) as pool:
        rows = pool.map(_anharm_task, tasks)
    keys = sorted({k for r in rows for k in r})
    first = ["model", "n_over_n0", "A_s", "T", "status", "F_anh", "anh_r_min", "anh_r_max", "F_e", "Gee_max_over_min",
             "F_mat", "lam_min", "lam_max", "dmu_max_e", "dmu_over_T_max"]
    order = [k for k in first if k in keys] + [k for k in keys if k not in first]
    rows = [{k: r.get(k, "") for k in order} for r in rows]
    save_csv("rev4_math_anharm.csv", rows, __file__,
             dict(models=PHYSICAL + STRESS, dens_n0=DENS, amps=AMPS, T=list(T_list), n0=0.16,
                  note="DD2_tab represented by DD2 (agreement 4-5 digits); SFHo_tab not evaluated "
                       "(CompOSE table not available in this environment)"))
    summ = {}
    for T in T_list:
        for grp, ms in (("physical", PHYSICAL), ("stress", STRESS)):
            for nb in DENS:
                for As in AMPS:
                    sel = [r for r in rows if r["model"] in ms and r["n_over_n0"] == nb and r["A_s"] == As
                           and r["T"] == T and r["status"] == "ok"]
                    if not sel:
                        continue
                    g = lambda k: [float(r[k]) for r in sel if r[k] != ""]
                    summ[f"T{T}_{grp}_n{nb}_As{As}"] = dict(
                        n_models=len(sel), F_anh=[min(g("F_anh")), max(g("F_anh"))],
                        F_e_total=[min(g("F_e")), max(g("F_e"))],
                        Gee_max_over_min=[min(g("Gee_max_over_min")), max(g("Gee_max_over_min"))],
                        F_mat=[min(g("F_mat")), max(g("F_mat"))] if g("F_mat") else None,
                        dmu_max_e_MeV=[min(g("dmu_max_e")), max(g("dmu_max_e"))],
                        dMe_path_max_over_0=max(g("dMe_path_max_over_0")))
    save_json("rev4_math_anharm_summary.json", summ, __file__, dict(source="results/rev4_math_anharm.csv"))
    return summ


def _actual_task(args):
    name, nb, As = args
    from via1.eos.tables import get_matter
    from via1.bounds.anharm import actual_work_ratio, N0
    try:
        o = actual_work_ratio(get_matter(name, "npemu"), nb * N0, As)
        o.update(model=name, n_over_n0=nb, A_s=As, status="ok")
    except Exception as e:
        o = dict(model=name, n_over_n0=nb, A_s=As, status=f"error: {e!r}")
    print("actual", name, nb, As, o.get("ratio_max"), flush=True)
    return o


def part_actual():
    """Actual max_g W/W_lin for the one-zone cycle with the real nonlinear cold thermodynamics (linear rate law)."""
    tasks = [(m, nb, As) for m in PHYSICAL + STRESS for nb in DENS for As in AMPS]
    with Pool(10) as pool:
        rows = pool.map(_actual_task, tasks)
    order = ["model", "n_over_n0", "A_s", "status", "ratio_max", "gG_at_max", "ratio_to_max_path_dM",
             "dM_path_max_over_0", "periodicity_residual", "edge"]
    rows = [{k: r.get(k, "") for k in order} for r in rows]
    save_csv("rev4_math_anharm_actual.csv", rows, __file__,
             dict(models=PHYSICAL + STRESS, dens_n0=DENS, amps=AMPS, T=0, rate="linear, scanned g G0 in [0.05,20]",
                  channel="electron (Y_mu frozen)", strain="ln(n/nbar) = A_s sin(theta)", N_steps=2000))
    phys = [r for r in rows if r["model"] in PHYSICAL and r["status"] == "ok"]
    stress = [r for r in rows if r["model"] in STRESS and r["status"] == "ok"]
    summ = {f"{grp}_As{As}": dict(ratio_max=[min(r["ratio_max"] for r in g if r["A_s"] == As),
                                             max(r["ratio_max"] for r in g if r["A_s"] == As)])
            for grp, g in (("physical", phys), ("stress", stress)) for As in AMPS}
    summ["all_below_1"] = all(r["ratio_max"] < 1 for r in phys + stress)
    save_json("rev4_math_anharm_actual_summary.json", summ, __file__, dict(source="results/rev4_math_anharm_actual.csv"))
    return summ


def part_scan():
    """Exact ranges of the non-separable suprathermal scan and the delta mu/T reached on the optimal orbits."""
    from via1.bounds.run_stategamma import task_B  # noqa: F401  (documents the scanned model)
    from via1.bounds.rate_laws import MURCA_C, DURCA_C
    from via1.bounds.collocation import periodic_orbit_colloc
    from via1.bounds.onezone import sine
    rows = _read_csv("bounds_stategamma_B.csv")
    prov = [l for l in (RESULTS / "bounds_stategamma_B.csv").read_text().splitlines() if l.startswith("#")]
    s, sd = sine()
    out = []
    for r in rows:
        kind = r["rate"]; A = float(r["A_phys"]); tT = float(r["tT"])
        p, q, (c1, c2, c3) = (6.0, 2.0 / 3.0, MURCA_C) if kind == "mUrca" else (4.0, 1.0 / 3.0, (*DURCA_C, 0.0))
        lam = float(r["lam_at_max"]); G = float(r["gamma0_at_max"])

        def R(u, th, lam=lam, G=G):
            ss = A * np.sin(th); T = np.exp(tT * ss); xi = lam * u / T
            return G * np.exp(q * ss) * T ** p * u * (1 + xi*xi*(c1 + xi*xi*(c2 + c3*xi*xi)))
        res = periodic_orbit_colloc(R, s, sd, N=1000)
        th = np.arange(1000) * 2 * np.pi / 1000
        xi = np.abs(lam * res["u"] / np.exp(tT * A * np.sin(th)))
        out.append(dict(rate=kind, A_phys=A, tT=tT, lam_at_max=lam, gamma0_at_max=G, ratio_max=float(r["ratio_max"]),
                        W_recomputed_ratio=float(res["W"] / (0.5 * np.pi)), max_dmu_over_T_at_optimum=float(xi.max()),
                        max_u=float(np.abs(res["u"]).max())))
    lams = np.logspace(-1, 2.3, 12)
    data = dict(source="results/bounds_stategamma_B.csv (script src/via1/bounds/run_stategamma.py, part B)",
                source_provenance=prov,
                model="R = gamma0 n^q T^p u (1 + c1 xi^2 + c2 xi^4 + c3 xi^6), xi = lam u/T, n = e^s, T = e^{tT s}, s = A sin(theta)",
                rates={"mUrca": dict(q=2 / 3, p=6), "dUrca": dict(q=1 / 3, p=4)},
                A_phys=sorted({float(r["A_phys"]) for r in rows}), tT=sorted({float(r["tT"]) for r in rows}),
                lam=dict(min=float(lams[0]), max=float(lams[-1]), n=12, spacing="log"),
                gamma0_over_omega=dict(min=1e-5, max=1e5, n0=31, refine=3,
                                       note="log grid, then 3 local refinements of 13 points around the maximum"),
                N_steps_per_period=dict(scan=int(json.loads(next(l for l in prov if l.startswith("# params:"))[len("# params:"):])["N"]), optima_reevaluated=1000,
                                        note="the scan (run_stategamma.py, part B) used N = 600 collocation steps per "
                                             "period; the optima were re-evaluated here with N = 1000"),
                lam_meaning=("lam = G b A / T0 = |A_Harris| A_phys / T0: the frozen-composition departure delta mu "
                             "per unit normalised u, in units of the background temperature"),
                ratio_max_overall=max(float(r["ratio_max"]) for r in rows),
                optima=out,
                max_dmu_over_T_at_optima=max(o["max_dmu_over_T_at_optimum"] for o in out))
    save_json("rev4_math_scan_ranges.json", data, __file__, {})
    return data


if __name__ == "__main__":
    parts = sys.argv[1:] or ["k2", "anharm", "actual", "scan"]
    if "k2" in parts:
        part_k2()
    if "scan" in parts:
        print(json.dumps(part_scan(), indent=1, default=float)[:3000])
    if "actual" in parts:
        print(json.dumps(part_actual(), indent=1))
    if "anharm" in parts:
        print(json.dumps(part_anharm(), indent=1))
