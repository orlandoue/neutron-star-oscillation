"""Refresh only the changed autonomous law, preserving the other 18 archived controls."""
import csv, json
from via1.provenance import RESULTS, save_json, save_csv
from via1.bounds.run_laws import run_one

def main():
    law = "mUrca suprathermal"
    row, curve = run_one(law)
    with (RESULTS/"bounds_laws.csv").open() as f:
        rows = list(csv.DictReader(l for l in f if not l.startswith("#")))
    old = json.loads((RESULTS/"bounds_laws_curves.json").read_text())
    curves = old["data"]
    assert len([r for r in rows if r["law"]==law]) == 1 and law in curves
    curves[law] = curve
    params = dict(old["provenance"]["params"], updated=law, unchanged_controls="baseline 1a6dc96")
    save_csv("bounds_laws.csv", [row if r["law"]==law else r for r in rows], __file__, params)
    save_json("bounds_laws_curves.json", curves, __file__, params)

if __name__ == "__main__":
    main()
