"""fast checks on the stored results, plus a
direct recomputation of two Delta M values at 2 n_sat with the analytic EoSs (no external tables needed)."""
import csv
import json
import math
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1] / "results"


def _js(name):
    p = R / name
    if not p.exists():
        pytest.fail(f"missing result file {name} (run the rev5 scripts)")
    return json.loads(p.read_text())["data"]


def test_table2_column_sets_and_rounding():
    d = _js("eos_rev5_table2.json")
    c9, c11 = d["column"]["npemu9"], d["column"]["all11"]
    assert c9["min"]["model"] == "SLy4" and c9["max"]["model"] == "NL3"
    assert c11["min"]["model"] == "SFHo_tab" and c11["max"]["model"] == "NL3"
    for s in (c9, c11):
        for k in ("low", "medium", "high"):
            assert s[k]["lo_rounded_down"] <= s[k]["ratio_lo"] + 1e-12
            assert s[k]["hi_rounded_up"] >= s[k]["ratio_hi"] - 1e-12
    # Table II uses npe mu for all 11 EoSs incl. the CompOSE tables (paper: 1.12, 2.69)
    assert math.isclose(c11["medium"]["ratio_lo"], 1.121, rel_tol=2e-3)
    assert math.isclose(c11["high"]["ratio_lo"], 2.697, rel_tol=2e-3)
    # direct evaluation at 0.30 agrees with the interpolated cached grids
    for name, e in d["eos_at_2nsat"].items():
        assert abs(e["dM"] / e["grid_interp"] - 1) < 0.04, name


def test_table2_cap_ratios():
    cap = _js("eos_rev5_table2.json")["cap"]
    assert math.isclose(cap["cap_at_2nsat"], 252.077, rel_tol=1e-4)
    assert cap["at_2nsat"]["ratio_bound_all"] >= 1800
    m = cap["min_active"]
    assert 440 < m["ratio_bound_all"]["value"] < 460 and m["ratio_bound_all"]["x"] == 3.0
    assert m["ratio_central"]["value"] > 850
    assert m["ratio_max11"]["value"] >= 33.0
    with open(R / "eos_rev5_cap_active.csv") as fh:
        rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    assert min(float(r["ratio_bound_all"]) for r in rows) == pytest.approx(m["ratio_bound_all"]["value"])
    assert min(float(r["x"]) for r in rows) == pytest.approx(cap["x_h"])


def test_dM_at_2nsat_direct_analytic():
    from via1.eos.tables import get_matter
    d = _js("eos_rev5_table2.json")["eos_at_2nsat"]
    for name in ("SLy4", "NL3"):
        o = get_matter(name, "npemu").moduli(0.30, 0.0)
        assert math.isclose(o["dM"], d[name]["dM"], rel_tol=1e-6), name


def test_subsat_errorbar_summary():
    s = _js("eos_rev5_subsat_summary.json")
    for tag in ("rev4", "rev5"):
        t = s[tag]
        assert t["max_errorbar_all"]["dMhi_over_MR"] >= t["max_central"]["dM_over_MR"] - 1e-12
        assert t["n_unreliable"] <= t["n_points"]
    assert s["rev4"]["n_points"] == 126 and s["rev4"]["n_unreliable"] == 53
    assert {"sfho", "dd2", "tntyst"} <= {r["eos"] for r in csv.DictReader(
        l for l in open(R / "eos_rev5_subsat.csv") if not l.startswith("#"))}


def test_shift_all_nine_models():
    s = _js("eos_rev5_shift_summary.json")
    models = {"SLy4", "DD2", "NL3", "NL3wr_0.03", "NL3wr_0.06", "FSU2", "FSU2wr_0.02", "FSU2wr_0.04", "FSU2wr_0.06"}
    for reg in ("npe", "npemu"):
        assert set(s[reg]["per_model_max_dMMR_shift"]) == models
        assert s[reg]["max_dMMR_shift"]["value"] == pytest.approx(max(s[reg]["per_model_max_dMMR_shift"].values()))


def test_tntyst_curve_matches_rev4():
    with open(R / "eos_rev5_tntyst_curve.csv") as fh:
        rows = {round(float(r["x"]), 2): r for r in csv.DictReader(l for l in fh if not l.startswith("#"))}
    assert len(rows) >= 9 and min(rows) == 1.0 and max(rows) == 3.0
    rev4 = _js("eos_rev4_micro_tntyst_npemu_summary.json")
    for x in (2.0, 3.0):
        k = f"npemu_nsat0.15_x{x}"
        assert float(rows[x]["dM_central"]) == pytest.approx(rev4["central"][k]["dM"], rel=1e-6)
        assert float(rows[x]["dM_bound_all"]) == pytest.approx(rev4["bound_all"][k], rel=1e-6)
