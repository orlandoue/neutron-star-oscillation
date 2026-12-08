"""conservative rounding of quoted numbers, the clean skip of rev5_table2 without the
external tables, and the CompOSE npe mu construction."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from via1.rev7_numbers import lower, upper, nearest, write_md

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("x,sig,expected", [
    (20.9629, 2, 20.0),        # C&R low / TNTYST bound: 20.96 -> >= 20, not 21
    (1676.15, 2, 1600.0),      # stress f-mode Q_min -> >= 1.6e3
    (50.8646, 2, 50.0),        # stress Q_loc at 3 n0
    (8.48319, 2, 8.4),         # bar core, Cowling
    (0.337632, 2, 0.33),       # bar tau, Cowling [s]
    (2800.66, 2, 2800.0),
])
def test_lower_bounds_round_down(x, sig, expected):
    r = lower(x, sig)
    assert r["rounded"] == pytest.approx(expected)
    assert r["rounded"] <= x
    assert r["direction"].startswith("down")


@pytest.mark.parametrize("x,sig,expected", [
    (0.176012, 3, 0.177),      # physical Delta M/M_R
    (0.0103175, 3, 0.0104),    # stress F_c
    (0.159183, 3, 0.160),
    (0.00536186, 2, 0.0054),
])
def test_upper_bounds_round_up(x, sig, expected):
    r = upper(x, sig)
    assert r["rounded"] == pytest.approx(expected)
    assert r["rounded"] >= x
    assert r["direction"].startswith("up")


def test_nearest_and_text():
    assert nearest(32.7435, 2, True)["text"] == "33"
    assert lower(0.0924, 3)["text"] == "0.0924"


def test_write_md_minimal(tmp_path):
    out = {"R5_2": {"phys_dMMR_cold": dict(upper(0.176012, 3), src="x.json")},
           "tau_visc": {"src": "s"}, "chan": {"n_stars": 45, "src": "c"},
           "radial_ratio": {"survey": {"src": "a"}, "realistic_test": {"src": "b"}},
           "channel_sum": {"src": "c"}, "subsat": {"src": "d"}, "bar_core_stress": {"src": "e"}}
    p = write_md(out, tmp_path / "t.md", csv_path=False)
    s = p.read_text(encoding="utf-8")
    assert "| 0.177 | 0.176012 | up | `x.json` |" in s and r"$\max\Delta M/M_R$" in s


def test_rev5_table2_skips_cleanly_without_tables(tmp_path):
    env = dict(os.environ, VIA1_COMPOSE_DIR=str(tmp_path / "none"), VIA1_TNTYST_DIR=str(tmp_path / "none"),
               PYTHONPATH=str(ROOT / "src"))
    before = (ROOT / "results" / "eos_rev5_table2.json").read_bytes()
    r = subprocess.run([sys.executable, "-m", "via1.eos.rev5_table2"], env=env, capture_output=True, text=True,
                       cwd=ROOT, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "skipped" in r.stdout
    assert (ROOT / "results" / "eos_rev5_table2.json").read_bytes() == before


def _have_compose():
    d = os.environ.get("VIA1_COMPOSE_DIR")
    return bool(d) and (Path(d) / "dd2").exists()


@pytest.mark.skipif(not _have_compose(), reason="CompOSE tables not available (VIA1_COMPOSE_DIR)")
def test_hs_dd2_with_muons_matches_dd2_rmf():
    """Check V3: HS(DD2) with muons added reproduces our DD2 RMF in npe mu (same nucleon model)."""
    from via1.eos.rev7_compose_npemu import get, T_COLD
    from via1.eos.tables import get_matter
    n = 2 * 0.16
    a = get("DD2_tab", "npemu").moduli(n, T_COLD)
    b = get_matter("DD2", "npemu").moduli(n, 0.0)       # as in the V3 check of rev7_compose_npemu
    ra, rb = a["dM"] / a["M_R"], b["dM"] / b["M_R"]
    assert ra == pytest.approx(rb, rel=0.01)
