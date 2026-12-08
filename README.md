# How much can Urca bulk viscosity damp a neutron-star oscillation?

Code, numerical results and figures for the article *How much can Urca bulk viscosity damp a neutron-star
oscillation? Rate-independent ceilings, their limits, and a consistency test for merger simulations* (O. Urbina-González). Every number quoted in the paper is
produced by a script in this repository; the full list, with unrounded values, rounding direction and source file, is
in [`results/quoted_numbers.md`](results/quoted_numbers.md).

## Contents

| Path | Content |
| --- | --- |
| `src/via1/bounds/` | Theorems A and B: numerical checks, adversarial searches, interval-arithmetic (Arb) certification of the $K_2$ bounds |
| `src/via1/eos/` | Equations of state (SLy4, RMF families at finite temperature, CompOSE tables) and the relaxation strength $\Delta M = M_U - M_R$ |
| `src/via1/modes/` | TOV, radial modes in GR, relativistic Cowling and full-GR (Lindblom–Detweiler) f-modes, dissipative eigenvalue tests |
| `src/via1/remnant/` | Compression of the $m=2$ bar in differentially rotating remnants |
| `src/via1/sims/` | Translation of bulk-viscosity prescriptions used in merger simulations |
| `src/via1/gw/` | Consequences for the post-merger gravitational-wave signal |
| `tests/` | Automated tests (`pytest`) |
| `results/` | Result files (CSV/JSON); each records its provenance: script, version, date and parameters |
| `figures/` | Vector figures of the paper |
| `paper/` | LaTeX source (`main.tex`, revtex4-2, with the appendices in `paper/proofs/`) and bibliography |

## Reproducing

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.lock      # Windows: .venv/Scripts/python
make test PY=.venv/bin/python      # ~3 min with the CompOSE tables; without them 14 tests are skipped
make results PY=.venv/bin/python   # recomputes every result (many CPU hours)
make figures PY=.venv/bin/python   # vector figures in figures/
make paper                         # paper/main.pdf (TeX with revtex4-2)
make all PY=.venv/bin/python       # all of the above: about 7 h wall time with 10 processes
```

- Without GNU make (e.g. Windows): `python tools/run_make.py --py .venv/Scripts/python all` runs the same recipes;
  `--resume-from <text>` resumes at the first recipe line containing the text.
- `make all` reuses the finite-temperature β-equilibrium points stored in `results/*_points.jsonl` (about 74 CPU-h).
  Delete those files to recompute them from scratch; `python -m via1.eos.checkpoint_spotcheck` recomputes a seeded
  random sample and compares it with the stored points.
- `requirements.lock` pins python-flint (Arb), needed for the computer-assisted proofs of the $K_2$ bounds.
- The CompOSE tables (SFHo, HS(DD2), TNTYST) are not redistributed. Set `VIA1_COMPOSE_DIR` and `VIA1_TNTYST_DIR` to the
  downloaded tables; sources and checksums are given in `src/via1/eos/compose.py` and `src/via1/eos/rev3_tntyst_table.py`.
- Result files record the commit of the development repository in which they were produced; this public repository
  contains the released state (tag `v1.0`).

## Citation

See [`CITATION.cff`](CITATION.cff). Licence: CC BY 4.0 (see [`LICENSE`](LICENSE)).
