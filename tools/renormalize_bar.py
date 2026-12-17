"""Reproduce the travelling-wave correction from the original archived tables.

Run with PYTHONPATH=src python tools/renormalize_bar.py in a checkout that
contains the original Git object below. The normal Makefile workflow instead
solves every model directly and does not require this migration.
"""
import csv
import io
import json
import subprocess

from via1.provenance import ROOT, save_csv, save_json

SOURCE = "1a6dc9602cbbafcf80f688c2d9a0afb3dd0f336c"
STEMS = ("remnant_audit_bar", "remnant_rev4_modes_bar_GR", "remnant_rev5_bar")


def corrected(value, field=""):
    """Double both 2E and viscous power. Leave the instantaneous quadrupole fixed."""
    if isinstance(value, dict):
        return {key: corrected(v, key) for key, v in value.items()}
    if isinstance(value, list):
        return [corrected(v, field) for v in value]
    if field.startswith("LGW_over_Edot"):
        return float(value) / 2
    if field.startswith("tauGW_"):
        return float(value) * 2
    return value


def original(name):
    return subprocess.check_output(["git", "show", f"{SOURCE}:results/{name}"], cwd=ROOT).decode()


def main():
    for stem in STEMS:
        name = stem + ("_backgrounds.csv" if stem == "remnant_rev5_bar" else ".csv")
        raw = io.StringIO(original(name))
        meta = {}
        for line in raw:
            if not line.startswith("# "):
                break
            key, val = line[2:].split(": ", 1)
            meta[key] = json.loads(val)
        data = csv.DictReader(raw, fieldnames=next(csv.reader([line])))
        save_csv(name, [corrected(row) for row in data], __file__,
                 dict(source=SOURCE, original=meta, angular_norm="32 pi / 15"))
        name = stem + "_summary.json"
        record = json.loads(original(name))
        save_json(name, corrected(record["data"]), __file__,
                  dict(source=SOURCE, original=record["provenance"], angular_norm="32 pi / 15"))


if __name__ == "__main__":
    main()
