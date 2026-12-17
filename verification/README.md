# Checks for the revised manuscript

The comparison run used a clean extraction of the second research package.
It had no Git directory, so output metadata from that run says "unknown".
The archived production outputs in results/ retain their provenance. Reproduced
mode sequences and turning points are included separately in this directory.
For the Python environment use requirements.lock, Python 3.12, single-threaded
BLAS and the external inputs described in the main README.

## Input checks

The CompOSE archive SHA-256 values and hashes of all required table members are
in compose_sha256.txt. The DD2 and two Togashi archive hashes matched the
CompOSE sidecars. The SFHo sidecar gave
abb880f8cd7b4fec59035b0130d2805aa5c38a45ac0ec39ce4e865c71f9b8914.
The distributed SFHo ZIP gave
e72da328e7f51c2f499336baea394a6bdba1f639ac6db0fe6e01b48403d9e02a.
For SFHo each of eos.t, eos.yq, eos.nb, eos.thermo, eos.compo and eos.micro was
independently fetched from the same provider and matched its archive member.
This check does not certify the underlying physics of the table.

## Repeating the calculations

Use a separate extracted copy with PYTHONPATH=src and both table directories
configured. Move the two archived checkpoint files listed below out of that
copy before running the balance calculations. Leave the originals intact.

- results/eos_rev6_shift_compose_points.jsonl
- results/eos_rev7_compose_npemu_shift_points.jsonl

Run the following commands in bash.

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VIA1_NPROC=1
for m in SFHo_tab DD2_tab; do
    python -m via1.eos.run_phase3 "$m"
    python -m via1.eos.make_mode_tables "$m"
done
for m in rev3_tntyst_table rev4_tntyst_npemu rev4_tntyst_npemu_independent rev5_tntyst_curve rev4_subsat rev5_subsat rev5_table2 rev6_shift_compose rev7_compose_npemu; do
    python -m "via1.eos.$m"
done
python -m via1.modes.run_audit_sequences
python tools/independent_checks.py
python -m pytest -q -rs --tb=short
~~~

The actual run overlapped independent jobs. The tabulated cold inputs were
regenerated before their use in the two tabulated stellar sequences.
The seven analytic stellar sequences used the cold tables in results/.
For the two-channel balance calculation a separate process started points
using the same stencil and job routine, with the regular driver reading
the checkpoint and filling in any missing points. No archived balance point was supplied to either calculation.

The results in stellar.txt separate fixed central densities from grid
positions scaled with the numerically determined maximum. A very flat mass
curve can move the maximiser while barely changing the maximum mass. Avoid
comparing divergent quantities at the turning point using relative errors.
The test suite and selected reruns do not amount to regenerating every
target of make all.

## Scope and precedent

The script tools/independent_checks.py does not import via1. The thermal
peak check starts from the tabulated response coefficients. This is a
separate implementation check within the project, not external peer review.

literature.json records deduplicated search hits from Crossref and OpenAlex,
including irrelevant hits for transparency. The queries sampled 16 topics
with up to six records per source. One Crossref request was rate limited.
The list is a search record and does not imply that every text was read.
The manuscript situates the sector inverse estimate relative to Lin
(10.7153/oam-10-51), the extremal spectral problem relative to Mattei and
Milton (arXiv:1602.03383) and Iyer (10.21203/rs.3.rs-11040921/v1),
and the variational argument relative to Barta (10.1088/1361-6382/ab472e).
The last two comparisons use the published abstracts. The one-pole cubic
threshold is consistent with arXiv:2610.33089. No priority certification
is implied.

## Comparison record

Each line of compose_comparison.txt gives the filename, original and new row
counts (top-level entries for JSON), number of changed numerical scalars,
number of differences outside tolerance, and a list containing the first
discrepancy if any. The 42 outputs agree to relative tolerance 1e-6 or
absolute tolerance 1e-9. The comparison ignores provenance and timings,
matches checkpoint rows by key, and treats matching NaNs as equal.
Both sets of checkpoint keys are complete (216 and 120). The regenerated
LaTeX column for Table II also matched byte for byte. See tools/compare_compose.py
for the comparison against a separate reproduction directory.
