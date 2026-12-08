"""symbolic linear bulk response of BDNK hydrodynamics (homogeneous compression).

Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_rev3_bdnk
Output: results/bounds_rev3_bdnk.json
"""
from via1.provenance import save_json
from via1.bounds.bdnk import checks


def main():
    out = checks()
    save_json("bounds_rev3_bdnk.json", {k: (bool(v) if isinstance(v, bool) else v) for k, v in out.items()}, __file__,
              {"sources": ["Kovtun arXiv:1907.08191 Eqs. (2.4a,b), footnote 8",
                           "Bemfica-Disconzi-Noronha arXiv:2009.11388 Eqs. (10a)-(10e), (12a)-(12b)"]})
    for k, v in out.items():
        print(k, ":", v)


if __name__ == "__main__":
    main()
