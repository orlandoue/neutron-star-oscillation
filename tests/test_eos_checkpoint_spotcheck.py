"""The checkpoint spot-check samples every checkpoint, deterministically for a fixed seed."""
from via1.eos import checkpoint_spotcheck as C
from via1.provenance import RESULTS


def test_sample_deterministic_and_covers_all_checkpoints():
    a = C.sample(2, 123)
    b = C.sample(2, 123)
    assert [(n, r["key"]) for n, _, r in a] == [(n, r["key"]) for n, _, r in b]
    present = {n for n in C.CKPTS if (RESULTS / n).exists()}
    assert {n for n, _, _ in a} == present
    assert all(k in ("npe", "npemu", "compose") for _, k, _ in a)
