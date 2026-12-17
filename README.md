# How much can Urca bulk viscosity damp a neutron-star oscillation?

Code, numerical results and figures for the article *How much can Urca bulk viscosity damp a neutron-star
oscillation? Rate-independent ceilings, their limits, and a consistency test for merger simulations* (O. Urbina-González). A selection of quoted results with rounding directions and sources is
in [`results/quoted_numbers.md`](results/quoted_numbers.md).

## External inputs and independent checks

For the complete test suite, choose a fresh directory outside this repository.
The helper downloads about 391 MB and checks the exact SHA-256 snapshots.
The SFHo snapshot differs from the checksum sidecar at CompOSE. See the [input manifest](verification/compose_sha256.txt)
and [verification report](verification/README.md). The kinetic models require
the archives themselves for eos.micro and the composition tests use eos.compo.
Keep both the archives and the extracted tables. Never reuse a cache from a
different table release.

~~~bash
export VIA1_COMPOSE_DIR="$HOME/urca-compose" VIA1_TNTYST_DIR="$HOME/urca-compose"
.venv/bin/python tools/prepare_compose.py "$VIA1_COMPOSE_DIR"
.venv/bin/python tools/prepare_compose.py "$VIA1_COMPOSE_DIR" --offline
make test PY=.venv/bin/python
.venv/bin/python tools/independent_checks.py
~~~

The independent checks use linear programming, quadrature, direct kinetic
solves, a scalar characteristic polynomial, and independent peak optimisation.
The thermal check starts from archived transfer coefficients.

## Revised research package

This working copy is derived from public commit 1a6dc9602cbbafcf80f688c2d9a0afb3dd0f336c.
The suffix "dirty" in generated metadata denotes local revisions relative to that baseline.
The SHA256SUMS file identifies the exact packaged files. No public release is implied.
The historical tag and citation files refer to the baseline.

After installing requirements.lock, run these commands from the project root for the revised analyses.
The archived inputs suffice for this subset. The all-state derivative calculation is CPU intensive.

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
.venv/bin/python -m via1.bounds.run_rev4_math k2
.venv/bin/python -m via1.eos.kinetic_grid
.venv/bin/python -m via1.eos.kinetic_response
.venv/bin/python -m via1.eos.kinetic_refine
.venv/bin/python -m via1.eos.kinetic_response --refine
.venv/bin/python -m via1.remnant.bar_compression --figure
.venv/bin/python -m via1.bounds.run_rev5_math
.venv/bin/python -m via1.eos.closure_check
.venv/bin/python -m via1.eos.closure_refine
.venv/bin/python -m via1.eos.closure_stencil
.venv/bin/python -m via1.modes.radial_variational
.venv/bin/python -m via1.rev7_numbers
.venv/bin/python -m pytest -q -rs
make paper
~~~

For the seventh-order modified Urca scans use the same environment and run

~~~bash
.venv/bin/python tools/refresh_urca.py
for module in run_convergence run_nlthermo run_thermal run_stategamma; do
    .venv/bin/python -m via1.bounds.$module || exit 1
done
.venv/bin/python -m via1.bounds.run_rev4_math scan
.venv/bin/python -m via1.bounds.figures
.venv/bin/python -m via1.bounds.make_figure
.venv/bin/python -m via1.rev7_numbers
~~~

The selective refresh retains the other 18 archived autonomous controls. Use via1.bounds.run_laws
to regenerate all controls. Ancillary oscillator and harmonic calculations labelled quintic
retain the original fifth-order model. The radial variational check uses archived modes.
The closure comparison uses three energy constraints on 108 states and a separate stencil
check for the exceptional state. See tests/test_second_review.py for regression checks.
CompOSE tables are external and are required for the skipped tests.

The bar CSVs and summaries already contain the travelling-wave correction.
The optional tools/renormalize_bar.py migration uses git show on the public baseline and requires that Git object.
For a fresh calculation from stellar models, use the audit-remnant target with the external inputs.
The main grid uses a 0.05 T derivative step. The six extrema selected for numerical sensitivity use 0.025 T.
The older four-state control file retains both original steps. The sector allowance of 0.03 was chosen after inspecting the grid.
See results/eos_kinetic_peaks.csv, results/eos_kinetic_refined_peaks.csv, and results/eos_kinetic_disk.csv.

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
  downloaded tables; the input manifest gives sources and SHA-256 digests.
- Result files record the commit of the development repository in which they were produced; this public repository
  contains the released state (tag `v1.0`).

## Citation

See [`CITATION.cff`](CITATION.cff). Licence: CC BY 4.0 (see [`LICENSE`](LICENSE)).
