"""Provenance helper: every result file records script, git commit, date and parameters."""
from __future__ import annotations
import csv, datetime, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def git_commit() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "--", ".", ":(exclude)results"], cwd=ROOT) != 0  # outputs do not count
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def meta(script: str, params: dict | None = None) -> dict:
    return {
        "script": os.path.relpath(script, ROOT).replace("\\", "/"),
        "commit": git_commit(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "params": params or {},
    }


def save_json(name: str, data: dict, script: str, params: dict | None = None) -> Path:
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps({"provenance": meta(script, params), "data": data}, indent=2, default=float))
    return p


def save_csv(name: str, rows: list[dict], script: str, params: dict | None = None) -> Path:
    """CSV with provenance as leading '#' comment lines (read with comment='#')."""
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / name
    m = meta(script, params)
    with p.open("w", newline="") as f:
        for k, v in m.items():
            f.write(f"# {k}: {json.dumps(v, default=float)}\n")
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return p
