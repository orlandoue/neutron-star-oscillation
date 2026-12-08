"""fast checks on the stored rev5 results."""
import csv
import json

import numpy as np
import pytest

from via1.provenance import RESULTS


def _csv(name):
    return list(csv.DictReader(l for l in open(RESULTS / name) if not l.startswith("#")))


def _json(name):
    d = json.load(open(RESULTS / name))
    return d.get("data", d)


def test_dissipative_fullgr_FSU2_below_first_order_ceiling():
    """the exact dissipative full-GR damping of FSU2 (1.4 Msun) never exceeds 1/Q_min of Table IV."""
    rows = _csv("modes_rev5_fullgr_dissipative_FSU2.csv")
    assert len(rows) >= 9
    r = np.array([float(x["ratio_Beff"]) for x in rows])
    assert np.all(r < 1.0)
    assert abs(float(rows[0]["Qmin_first_order"]) - 2800.7) < 1.0
    assert max(float(x["residual"]) for x in rows) < 1e-6


def test_hot_and_rotation_checks():
    d = _json("modes_rev5_misc.json")
    h = d["hot"]
    assert abs(h["Qmin_cold"] - 2800.7) < 1.0                       # reproduces Table IV
    # uniform Delta M/M_R = h: Q = 1/(h/2 * F_c,eff) exactly
    assert h["Qmin_uniform_heat_max"] == pytest.approx(1 / (0.5 * h["heat_max"] * h["Fc_eff"]), rel=1e-6)
    assert h["Qmin_hot_profile"] <= h["Qmin_cold"] * (1 + 1e-9)
    rot = d["rotation"]
    for k in ("frot_0.5", "frot_1.0"):
        assert rot[k]["Qmin_rot_freq_term_min"] >= rot[k]["Qmin_global_over_factor_max"] * (1 - 1e-12)


def test_bar_audit_numbers():
    """the stored bar results; the minima are set by the most compact star (0.97 M_max)."""
    a = _json("remnant_rev5_bar_summary.json")["audit"]
    g = a["GR|physical|cold"]
    assert g["LGW_over_Edot_GR_min"] == pytest.approx(42.71, abs=0.01)
    assert g["LGW_over_Edot_Cow_min"] == pytest.approx(5.12, abs=0.01)
    assert g["argmin_GR"][0] == "FSU2" and g["argmin_GR"][1] > 2.0       # FSU2 at 0.97 M_max = 2.01 Msun
    e = a["GR|physical|envelope"]
    assert e["LGW_over_Edot_Cow_min"] == pytest.approx(4.04, abs=0.01)
    c = a["Cow|physical|cold"]
    assert c["tau_in_ms_min"] == pytest.approx(337.8, abs=0.2)
    assert c["tau_sig_ms_min"] == pytest.approx(28.40, abs=0.02)


def test_bar_cowling_root_is_fmode():
    """The Cowling root used by bar_compression.fmode is the nodeless l=2 f-mode on all 32
    backgrounds (rev3/rev4 and rev5); the lower roots found below it are g-modes (f < 0.43 kHz, F_c > 1)."""
    d = _json("remnant_rev5_bar_cowling_fix_summary.json")
    assert d["n_stars"] == 32 and d["all_used_are_fmode"] and not d["mismatches"]
    assert d["max_f_lower_root_kHz"] < 0.5 < d["min_f_used_kHz"]
    assert all(s["nodes_xr_GR"] == 0 for s in d["stars"])
    rows = _csv("remnant_rev5_bar_cowling_fix.csv")
    for r in rows:
        if r["used_by_bar"] == "True":
            assert r["nodes_xr"] == "0" and r["nodes_V"] == "0" and float(r["Fc_U"]) < 1
        elif float(r["f_kHz"]) < 0.5:
            assert float(r["Fc_U"]) > 1          # g-modes: compression exceeds kinetic energy scale
