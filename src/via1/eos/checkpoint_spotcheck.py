"""Recompute a seeded random sample of checkpointed points with the current code and compare.

    python -m via1.eos.checkpoint_spotcheck [--k K] [--seed S]      (VIA1_NPROC, default 10)

`make all` reuses the versioned checkpoint files results/*_points.jsonl (about 74 CPU-h of finite-T
beta-equilibrium solves).  This script draws K points per checkpoint (seed S), recomputes them with the
same job function that wrote them, and reports the largest relative difference of every numeric field
(except timing).  Checkpoints covered:
  eos_audit_shift_points.jsonl, eos_rev5_shift_npe_points.jsonl          -> audit_shift._job      (npe)
  eos_audit_shift_npemu_points.jsonl, eos_rev5_shift_npemu_points.jsonl  -> audit_shift._job_mu   (npemu)
  eos_rev6_shift_compose_points.jsonl                                    -> rev6_shift_compose._job (CompOSE tables)
Output: results/eos_checkpoint_spotcheck.csv, results/eos_checkpoint_spotcheck_summary.json.
"""
from __future__ import annotations
import os, sys, json, random
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from ..provenance import RESULTS, save_csv, save_json

CKPTS = {
    "eos_audit_shift_points.jsonl": "npe",
    "eos_rev5_shift_npe_points.jsonl": "npe",
    "eos_audit_shift_npemu_points.jsonl": "npemu",
    "eos_rev5_shift_npemu_points.jsonl": "npemu",
    "eos_rev6_shift_compose_points.jsonl": "compose",
}
SKIP = {"seconds", "key", "model"}


def _run(args):
    kind, model, n, T = args
    if kind == "npe":
        from .audit_shift import _job
    elif kind == "npemu":
        from .audit_shift import _job_mu as _job
    else:
        from .rev6_shift_compose import _job
    return _job((model, n, T))


def sample(k, seed):
    rng = random.Random(seed)
    tasks = []
    for name, kind in CKPTS.items():
        p = RESULTS / name
        recs = {}
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["key"]] = r          # last record for a key wins (as in the loaders)
        keys = sorted(recs)
        for key in rng.sample(keys, min(k, len(keys))):
            r = recs[key]
            tasks.append((name, kind, r))
    return tasks


def main():
    k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 3
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 20261207
    tasks = sample(k, seed)
    with Pool(int(os.environ.get("VIA1_NPROC", "10"))) as pool:
        new = pool.map(_run, [(kind, r["model"], r["n"], r["T"]) for _, kind, r in tasks])
    rows, worst = [], {}
    for (name, kind, old), nw in zip(tasks, new):
        mx, fld = 0.0, ""
        for f, v in old.items():
            if f in SKIP or not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            w = nw.get(f)
            if w is None:
                continue
            d = abs(v - w) / max(abs(v), abs(w), 1e-300) if (v or w) else 0.0
            if d > mx:
                mx, fld = d, f
        rows.append(dict(checkpoint=name, key=old["key"], max_rel_diff=mx, field=fld))
        worst[name] = max(worst.get(name, 0.0), mx)
    save_csv("eos_checkpoint_spotcheck.csv", rows, __file__, {"k": k, "seed": seed})
    save_json("eos_checkpoint_spotcheck_summary.json",
              {"n_points": len(rows), "max_rel_diff_by_checkpoint": worst,
               "max_rel_diff": max(worst.values()) if worst else None},
              __file__, {"k": k, "seed": seed})
    for r in rows:
        print("%-42s %-32s %.2e %s" % (r["checkpoint"], r["key"], r["max_rel_diff"], r["field"]))
    print("max:", max(worst.values()))


if __name__ == "__main__":
    main()
