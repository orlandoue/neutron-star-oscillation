"""Rev4 math: Arb certificate of K_2 < 1 (k2_arb.py), agreement with mpmath.iv (k2_power.py), and the
Prop. nlthermo(c) anharmonicity factor (anharm.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

try:  # the computer-assisted proof needs python-flint (Arb); a missing package is an error, not a skip
    import flint  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise ImportError("python-flint is required for the Arb certificate of K_2 (pip install python-flint==0.9.0)") from exc
from flint import arb  # noqa: E402

from via1.bounds import k2_arb as ka  # noqa: E402
from via1.bounds import k2_power as kp  # noqa: E402
from via1.bounds.anharm import factor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _prec():
    ka.set_prec(128)


def test_moments_exact():
    for m in range(0, 12):
        assert ka._moment(m) == arb(kp.sin_moment(m).numerator) / kp.sin_moment(m).denominator


def test_series_coefficients_match_iv():
    """Point-Q Taylor coefficients of P from Arb lie in (or overlap) the mpmath.iv enclosures."""
    N = 12
    J = ka.series_jets(ka.qcell("2.5"), N)
    civ = kp.series_coefficients(2.5, N, "iv")
    for j in range(N + 1):
        a = ka._coef(J["P"].V, j)
        iv = civ["P"][j]
        lo, hi = float(iv.a), float(iv.b)
        assert float(a.mid()) == pytest.approx(0.5 * (lo + hi), abs=1e-25 + 1e-20 * abs(lo))


def test_P1_at_zero_is_Q_over_4():
    enc = ka.P1Arb("3.0", None, K=20, rho=0.6, Amax="0.3")
    v = enc.p(arb(0))
    assert v.contains(arb(3) / 4)


def test_K2_point_against_quadrature_and_series():
    for q, A in [("1.6", "0.2"), ("3.0", "0.3"), ("4.8", "0.25")]:
        e = ka.K2_point_arb(q, A)
        assert float(e.rad()) < 1e-30
        m = float(kp.K2_mp(float(q), float(A), dps=30))
        assert abs(float(e.mid()) - m) < 1e-14
    # small-A asymptotics K2 = 1 - Q A^2/8 + c4 A^4
    e = ka.K2_point_arb("2.0", "0.01")
    assert abs(float(e.mid()) - kp.K2_series(2.0, 0.01)) < 1e-11


def test_box_certificate_quick():
    """A few Q-cells of the corollary domain re-checked quickly (coarse partition)."""
    r = ka.certify_box_arb(qlo="4.6", qhi="4.8", Amax="0.3", nq0=20, nz=40)
    assert r["ok"] and not r["failures"]
    assert r["K2_lower"] > 0.97 and r["kappa_lower"] > 0.0


def test_box_fails_beyond_Astar():
    """Sanity: the method must NOT prove K2<1 where it is false (Q=4.8, A up to 0.35 > A*=0.3023)."""
    r = ka.certify_box_arb(qlo="4.79", qhi="4.8", Amax="0.35", nq0=2, nz=40, rho=0.7, max_depth=2)
    assert not r["ok"]


def test_Astar_enclosure_arb():
    c = ka.certify_Astar_arb("4.8", 0.30225062, delta=1e-6, delta1=2e-3, nz=100)
    assert c["ok"], c


def test_certificate_file_and_agreement_with_iv():
    p = ROOT / "results" / "rev4_math_k2_arb.json"
    if not p.exists():
        pytest.skip("run: python -m via1.bounds.run_rev4_math k2")
    d = json.loads(p.read_text())["data"]
    assert d["box"]["ok"] and d["all_Astar_ok"] and d["all_stair_ok"]
    assert d["domain"]["Q"] == ["1.6", "4.8"]
    assert d["box"]["K2_lower"] > 0.9773 and d["box"]["kappa_lower"] > 0.0154
    # like-for-like partition: Arb vs mpmath.iv agree to 1e-6 on min lower bound of P1 and on K2_lower
    same = d["box_same_partition_as_iv"]; iv = d["iv_certificate"]
    assert abs(same["min_P1_lower"] - iv["min_P1_lower"]) < 1e-5
    assert abs(same["K2_lower"] - iv["K2_lower"]) < 1e-5
    assert all(pc["abs_diff_upper"] < 1e-30 for pc in d["point_checks"])


# ------------------------------------------------------------------ anharmonicity
def test_factor_constant_G_is_one():
    assert factor(2.0, 2.0, 2.0) == pytest.approx(1.0)
    # small symmetric variation: 1 + 2 eps
    eps = 0.01
    assert factor(1 + eps, 1 - eps, 1.0) == pytest.approx(1 + 2 * eps)


def test_anharm_linearised_excursion_and_limit():
    """For DD2 at 2 n0: the exact composition range of the cycle agrees with |A| A_s/G to first order,
    and the anharmonic factor tends to 1 as A_s -> 0."""
    from via1.eos.tables import get_matter
    from via1.bounds.anharm import analyse, N0
    m = get_matter("DD2", "npemu")
    o1 = analyse(m, 2 * N0, 0.01, nn=5, ny=3)
    o2 = analyse(m, 2 * N0, 0.1, nn=5, ny=3)
    # exact half-range of Y_e on the cycle = linearised |(G^{-1} A)_e| A_s (both channels relax)
    assert o1["dYe_range"] / 2 == pytest.approx(o1["dYe_linear_allch"], rel=0.02)
    assert abs(o1["F_anh"] - 1) < 0.01
    assert abs(o1["F_anh"] - 1) < abs(o2["F_anh"] - 1)
    assert o1["Gee0"] > 0


def test_anharm_results_file():
    p = ROOT / "results" / "rev4_math_anharm_summary.json"
    if not p.exists():
        pytest.skip("run: python -m via1.bounds.run_rev4_math anharm")
    d = json.loads(p.read_text())["data"]
    for k, v in d.items():
        assert v["F_anh"][0] >= 1.0 - 1e-9
        assert v["F_e_total"][1] >= v["F_anh"][0] - 1e-9
