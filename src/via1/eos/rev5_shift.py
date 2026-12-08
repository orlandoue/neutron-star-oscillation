"""finite-T shift of beta equilibrium for ALL nine physically consistent analytic EoSs.

    python -m via1.eos.rev5_shift            (run + analyse; checkpointed, parallel; VIA1_NPROC, default 10)
    python -m via1.eos.rev5_shift --analyse-only

Method: identical to src/via1/eos/audit_shift.py (same stencil, grids N_LIST x T_LIST, h = 0.04, same steady-state
solver, same Schur-complement definition of M_R^shift); this module only (i) widens the model list to the nine
analytic EoSs of tab:eos (SLy4, DD2, NL3, NL3wr_0.03, NL3wr_0.06, FSU2, FSU2wr_0.02/0.04/0.06) in both npe and npemu,
and (ii) writes to NEW checkpoint/result files (results/eos_rev5_shift_*), seeded with the points already in the
round-3 checkpoints (results/eos_audit_shift_points.jsonl, eos_audit_shift_npemu_points.jsonl; read-only).
Outputs: results/eos_rev5_shift_npe.csv, eos_rev5_shift_npemu.csv (+ *_points.jsonl), eos_rev5_shift_summary.json.
The two CompOSE tables (SFHo, HS(DD2)) are npe without Urca-rate microphysics in our code -> not covered.
"""
from __future__ import annotations
import os, sys, json, contextlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from . import audit_shift as A
from .. import provenance as PV

MODELS = ["SLy4", "DD2", "NL3", "NL3wr_0.03", "NL3wr_0.06", "FSU2", "FSU2wr_0.02", "FSU2wr_0.04", "FSU2wr_0.06"]
CK_NPE = PV.RESULTS / "eos_rev5_shift_npe_points.jsonl"
CK_MU = PV.RESULTS / "eos_rev5_shift_npemu_points.jsonl"
OLD_NPE = PV.RESULTS / "eos_audit_shift_points.jsonl"
OLD_MU = PV.RESULTS / "eos_audit_shift_npemu_points.jsonl"
N0 = A.N0


def _seed(new, old):
    if not new.exists():
        lines = [l for l in old.read_text().splitlines() if l.strip()] if old.exists() else []
        new.write_text("".join(l + "\n" for l in lines))


@contextlib.contextmanager
def _redirect(rename):
    """Point audit_shift at the rev5 checkpoints and rename its outputs (provenance: this script)."""
    o1, o2, o3 = A._ckpt_path, A._ckpt_mu, PV.save_csv
    A._ckpt_path = lambda: CK_NPE
    A._ckpt_mu = lambda: CK_MU
    PV.save_csv = lambda name, rows, script, params=None: o3(
        rename.get(name, name), rows, __file__, dict(params or {}, method_module="src/via1/eos/audit_shift.py"))
    try:
        yield
    finally:
        A._ckpt_path, A._ckpt_mu, PV.save_csv = o1, o2, o3


def run(nproc):
    _seed(CK_NPE, OLD_NPE); _seed(CK_MU, OLD_MU)
    with _redirect({}):
        A.run_points_mu(A.stencil(MODELS, (A.H,)), nproc)
        A.run_points(A.stencil(MODELS, (A.H,)), nproc)


def analyse():
    ren = {"eos_audit_shift.csv": "eos_rev5_shift_npe.csv", "eos_audit_shift_npemu.csv": "eos_rev5_shift_npemu.csv"}
    with _redirect(ren):
        r_npe = A.analyse(MODELS)
        r_mu = A.analyse_mu(MODELS)
    summ = {}
    for tag, rows in (("npe", r_npe), ("npemu", r_mu)):
        s = {}
        for key in ("dMMR_naive", "dMMR_shift"):
            n0 = [r for r in rows if r["n_n0"] >= 1.0]
            b = max(n0, key=lambda r: r[key])
            s[f"max_{key}"] = dict(value=float(b[key]), model=b["model"], n_n0=b["n_n0"], T=b["T"])
        for nn in (2.0, 3.0):
            sel = [r for r in rows if r["n_n0"] == nn and r["T"] <= 5.0]
            b = min(sel, key=lambda r: r["Q_shift"])
            s[f"Qmin_shift_{int(nn)}n0_T<=5"] = dict(value=float(b["Q_shift"]), model=b["model"], T=b["T"])
            b = min(sel, key=lambda r: r["Q_naive"])
            s[f"Qmin_naive_{int(nn)}n0_T<=5"] = dict(value=float(b["Q_naive"]), model=b["model"], T=b["T"])
        rat = [r["ratio_dM_shift_naive"] for r in rows]
        s["ratio_shift_naive_range"] = [float(min(rat)), float(max(rat))]
        s["per_model_max_dMMR_shift"] = {m: float(max(r["dMMR_shift"] for r in rows if r["model"] == m))
                                         for m in MODELS}
        s["per_model_max_dMMR_naive"] = {m: float(max(r["dMMR_naive"] for r in rows if r["model"] == m))
                                         for m in MODELS}
        s["n_negative_dM_shift"] = int(sum(r["dM_shift"] <= 0 for r in rows))
        summ[tag] = s
    PV.save_json("eos_rev5_shift_summary.json", summ, __file__,
                 dict(models=MODELS, N_LIST=A.N_LIST, T_LIST=A.T_LIST, h=A.H))
    print(json.dumps(summ, indent=1, default=float))
    return summ


if __name__ == "__main__":
    if "--analyse-only" not in sys.argv:
        run(int(os.environ.get("VIA1_NPROC", "10")))
    analyse()
