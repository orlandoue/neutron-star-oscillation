"""finite-T beta-equilibrium shift for the CompOSE tables (src/via1/eos/rev6_shift_compose.py).

Data policy: the results-file tests always run.  The table tests need VIA1_COMPOSE_DIR (as the other CompOSE tests);
if the variable is set, the eos.zip files MUST be there (a missing table is a failure, not a skip)."""
import csv, json, os
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CDIR = os.environ.get("VIA1_COMPOSE_DIR", "")
needs_tables = pytest.mark.skipif(not CDIR, reason="VIA1_COMPOSE_DIR not set (CompOSE tables)")


def _rows(name):
    return [r for r in csv.DictReader(l for l in (RES / name).open() if not l.startswith("#"))]


# ------------------------------------------------------------------ results files (always run)
def test_results_have_provenance_and_full_grid():
    txt = (RES / "eos_rev6_shift_compose.csv").read_text()
    assert "# script: \"src/via1/eos/rev6_shift_compose.py\"" in txt and "# commit:" in txt
    rows = _rows("eos_rev6_shift_compose.csv")
    assert {(r["model"], float(r["n_n0"]), float(r["T"])) for r in rows} == {
        (m, n, T) for m in ("SFHo_tab", "DD2_tab") for n in (1.0, 2.0, 3.0) for T in (1.0, 3.0, 5.0, 10.0)}
    js = json.loads((RES / "eos_rev6_shift_compose.json").read_text())
    assert js["provenance"]["script"] == "src/via1/eos/rev6_shift_compose.py"


def test_results_internal_consistency():
    for r in _rows("eos_rev6_shift_compose.csv"):
        f = {k: float(v) for k, v in r.items() if k != "model"}
        # Schur complement = A A_eff / |B_eff| only if the Maxwell relation P_Y = -n^2 d(dmu)/dn holds; for the
        # cubic table interpolant it holds to a few per cent (max 4.1 %, HS(DD2) at n0, T = 10 MeV)
        assert f["dM_shift"] == pytest.approx(f["dM_AAeffB"], rel=0.05)
        assert f["dM_shift"] > 0 and f["A"] * f["A_eff"] > 0
        assert f["ratio_dM_shift_naive"] == pytest.approx(f["dM_shift"] / f["dM_naive"], rel=1e-9)
        # validation (c): stencil h = 0.04 vs 0.08 and Jacobian step rel = 0.03 vs 0.015
        assert abs(f["dMMR_shift_h008"] / f["dMMR_shift"] - 1) < 0.05
        assert abs(f["dMMR_shift_relJ0015"] / f["dMMR_shift"] - 1) < 0.02
        # validation (a): small T -> shift -> 0
        if f["T"] == 1.0:
            assert abs(f["mu_Delta"]) < 0.5 and abs(f["ratio_dM_shift_naive"] - 1) < 0.05


def test_results_validation_b_hsdd2_vs_analytic():
    js = json.loads((RES / "eos_rev6_shift_compose.json").read_text())["data"]
    for c in js["validation_b_HSDD2_vs_analytic_DD2"]:
        assert abs(c["d_ms_n"]) < 0.5 and abs(c["d_ms_p"]) < 0.5 and abs(c["d_U_n"]) < 0.5 and abs(c["d_U_p"]) < 0.5
        assert abs(c["rate_ratio_mU_ec"] - 1) < 0.05
    for h in js["validation_a_hot_table_naive_dM"]:
        assert abs(h["rel_diff"]) < 1e-6


# ------------------------------------------------------------------ CompOSE tables (need VIA1_COMPOSE_DIR)
@needs_tables
def test_tables_present():
    for name in ("sfho", "dd2"):
        assert (Path(CDIR) / name / "eos.zip").exists(), f"VIA1_COMPOSE_DIR set but {name}/eos.zip missing"


@needs_tables
def test_micro_columns_complete_and_consistent():
    """eos.micro holds m^D/m and V for n, p on the full grid; U = mu - nu(n_N, m*, T) equals the tabulated V."""
    from via1.eos import rev6_shift_compose as R
    for mod, name in R.MODELS.items():
        mi = R.load_micro(name)
        assert int(mi["n_unknown_index"]) == 0
        assert all(np.isfinite(mi[k]).all() for k in ("msn_r", "msp_r", "Vn", "Vp"))
        m = R.get(mod)
        for r in (1.0, 2.0, 3.0):
            n, T = r * R.N0, 5.0
            Y = m.equilibrium_T(n, T)
            dn, dp, de = m.urca_disps(n, T, Y)
            x = m.micro(n, T, Y[0])
            assert abs(dn.U - x["V_n"]) < 0.1 and abs(dp.U - x["V_p"]) < 0.1
            assert 0 < dp.ms < dn.ms < m.mn
            assert dn.mu - dp.mu - de.mu == pytest.approx(float(m.state(n, T, Y)["dmu"][0]), abs=1e-9)


@needs_tables
def test_hsdd2_rate_inputs_equal_analytic_dd2():
    from via1.eos import rev6_shift_compose as R
    from via1.eos.rmf import DDRMF
    from via1.eos.urca import nucleon_disps, mU_rates
    m = R.get("DD2_tab"); dd = DDRMF()
    for r in (1.0, 2.0, 3.0):
        n, T = r * R.N0, 5.0
        Y = m.equilibrium_T(n, T)
        dn, dp, de = m.urca_disps(n, T, Y)
        an, ap = nucleon_disps(dd, n * (1 - Y[0]), n * Y[0], T)
        assert abs(dn.ms - an.ms) < 0.1 and abs(dp.ms - ap.ms) < 0.1
        assert abs(dn.U - an.U) < 0.1 and abs(dp.U - ap.U) < 0.1
        assert np.allclose(mU_rates(dn, dp, de, T), mU_rates(an, ap, de, T), rtol=0.02)


@needs_tables
def test_steady_state_point_reproduces_checkpoint():
    """Key test: recompute one steady-state point from the tables and compare with the stored result."""
    from via1.eos import rev6_shift_compose as R
    from via1.eos.urca import mu_delta
    P = R.load_points()
    n, T = 2 * R.N0, 5.0
    m = R.get("SFHo_tab")
    d = mu_delta(m, n, T, xtol=2e-5)
    assert d == pytest.approx(P[R.A._key("SFHo_tab", n, T)]["mu_Delta"], abs=2e-3)
