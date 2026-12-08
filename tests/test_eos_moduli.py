"""Phase 3 tests: moduli, Delta M cross-checks, FD convergence, seed and literature comparisons."""
import os
import numpy as np
import pytest
from via1.eos.skyrme import Skyrme
from via1.eos.rmf import DDRMF, NLRMF
from via1.eos.matter import Matter
from via1.eos.harris import Parabolic, dM_n0_harris, tau_min_n0_harris
from via1.eos.constants import N0


def _three_way(o, p, rtol):
    dM_path = p["M_U"] - p["M_R"]
    assert o["M_U"] >= o["M_R"] > 0
    assert np.isclose(o["dM"], o["dM_AB"], rtol=rtol)
    assert np.isclose(o["dM"], dM_path, rtol=50 * rtol)
    assert np.isclose(o["M_U"], p["M_U"], rtol=1e-7) and np.isclose(o["M_R"], p["M_R"], rtol=1e-7)


@pytest.mark.parametrize("reg", ["npe", "npemu"])
@pytest.mark.parametrize("r", [1.0, 2.0, 3.0])
def test_cold_sly4_three_methods(reg, r):
    m = Matter(Skyrme(), reg)
    _three_way(m.moduli(r * N0, 0.0), m.moduli_path(r * N0, 0.0), 1e-8)


def test_hot_isentropic_three_methods_sly4():
    m = Matter(Skyrme(), "npemu")
    _three_way(m.moduli(0.32, 5.0), m.moduli_path(0.32, 5.0), 1e-7)


def test_trapped_three_methods_sly4():
    m = Matter(Skyrme(), "trapped", YL=0.2)
    _three_way(m.moduli(0.24, 30.0), m.moduli_path(0.24, 30.0), 1e-6)


def test_rmf_hot_schur_vs_AB():
    for mod in (DDRMF(), NLRMF("IUFSU")):
        o = Matter(mod, "npemu").moduli(0.32, 5.0)
        assert o["M_U"] > o["M_R"] > 0 and np.isclose(o["dM"], o["dM_AB"], rtol=1e-7)


def test_fd_convergence():
    m = Matter(DDRMF(), "npe")
    Y = m.equilibrium_T(0.24, 5.0)
    vals = [m.moduli(0.24, 5.0, Y=Y, rel=h)["dM"] for h in (8e-3, 4e-3, 2e-3, 1e-3)]
    d = np.abs(np.diff(vals))
    assert d[-1] < 1e-7 * abs(vals[-1]) and d[0] > d[1]      # 4th-order convergence then round-off floor


def test_seed_numbers_reproduced():
    # exploratory reference values: Q_min local 67.0, 664.7, 2281.1 (L=46) and 11.8, 30.4, 55.6 (dL=60) at 1, 2, 3 n0
    exp = {0.0: [67.0, 664.7, 2281.1], 60.0: [11.8, 30.4, 55.6]}
    for dL, qs in exp.items():
        m = Matter(Skyrme(dL=dL), "npemu")
        for r, q in zip((1, 2, 3), qs):
            assert abs(m.moduli(r * N0, 0.0)["Qmin"] - q) < 0.15 + 1e-3 * q


@pytest.mark.parametrize("J,L,Ks", [(32, 46, -120), (32, 80, 0), (30, 40, -150)])
def test_harris_closed_form(J, L, Ks):
    o = Matter(Parabolic(J=J, L=L, Ksym=Ks), "npe").moduli(0.16, 0.0)
    d, x = dM_n0_harris(J, L)
    assert abs(o["Y"][0] - x) < 1e-4                  # massive vs massless electrons
    assert abs(o["dM"] / d - 1) < 0.03                # Harris Eq. (22) is leading order in x_p
    w = 2 * np.pi * 1e3
    assert abs(2 * o["M_U"] / (w * o["dM"]) / tau_min_n0_harris(J, L, 230, Ks, w) - 1) < 0.06


def test_conformal_point_zero():
    # Harris Eq. (14): with linear S(n) and J = L the proton fraction is stationary at n0 -> Delta M = 0
    o = Matter(Parabolic(J=32, L=32), "npe").moduli(0.16, 0.0)
    assert o["dM"] < 1e-6 * o["M_R"]


@pytest.mark.skipif(not os.environ.get("VIA1_COMPOSE_DIR"), reason="CompOSE tables not available")
def test_dd2_vs_compose_table():
    from via1.eos.compose import CompOSEMatter
    t = CompOSEMatter("dd2", "npe"); d = Matter(DDRMF(), "npe")
    for r in (1.0, 2.0, 3.0):
        a = t.moduli(r * N0, 5.0); b = d.moduli(r * N0, 5.0)
        assert abs(a["Y"][0] - b["Y"][0]) < 2e-4
        assert np.isclose(a["P"], b["P"], rtol=2e-4) and np.isclose(a["M_R"], b["M_R"], rtol=2e-3)
        assert np.isclose(a["dM"], b["dM"], rtol=0.02)
