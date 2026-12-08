"""Tests for: semi-analytic Jacobian (trapped method agreement), trapped muon
flavour, full-phase-space Urca rates and the finite-T beta-equilibrium shift (Alford et al.)."""
import warnings
import numpy as np
import pytest
from via1.eos.matter import Matter
from via1.eos.tables import get_nucleons, get_matter
from via1.eos import urca as U

warnings.filterwarnings("ignore", category=RuntimeWarning)


def test_trapped_three_methods_worst_case():
    """Y_L = 0.1, T = 10 MeV, Y_nu ~ 0: the legacy FD Jacobian was 21 % off here; now <= 1e-6."""
    m = Matter(get_nucleons("SLy4_L76"), "trapped", 0.1)
    o = m.moduli(0.48, 10.0)
    p = m.moduli_path(0.48, 10.0, h=1e-3, order=6)
    assert abs(o["dM"] - o["dM_AB"]) <= 1e-8 * abs(o["dM"])
    assert abs(o["dM"] - (p["M_U"] - p["M_R"])) <= 1e-6 * abs(o["dM"])
    m.jac = "fd"
    assert abs(m.moduli(0.48, 10.0)["dM"] / o["dM"] - 1) > 0.1      # documents the old truncation error


def test_semi_matches_fd_where_fd_is_reliable():
    m = Matter(get_nucleons("SLy4"), "trapped", 0.2)
    Y = m.equilibrium_T(0.24, 30.0)
    from via1.eos.jacobian_semi import jacobian_semi
    Js = jacobian_semi(m, 0.24, 30.0, Y[None, :])[0]
    Jf = m.jacobian(0.24, 30.0, Y)
    assert np.allclose(Js, Jf, rtol=2e-6, atol=1e-9 * np.abs(Jf).max())


def test_semi_npemu_hot_three_methods():
    m = Matter(get_nucleons("SLy4"), "npemu")
    o = m.moduli(0.32, 5.0)
    p = m.moduli_path(0.32, 5.0, h=1e-3, order=6)
    assert abs(o["dM"] - o["dM_AB"]) <= 1e-8 * o["dM"]
    assert abs(o["dM"] - (p["M_U"] - p["M_R"])) <= 1e-6 * o["dM"]


def test_trapped_muon_flavour_methods_and_schur_monotonicity():
    m = Matter(get_nucleons("SLy4"), "trapped_mu", 0.3)
    o = m.moduli(0.32, 30.0)
    p = m.moduli_path(0.32, 30.0, h=1e-3, order=6)
    assert abs(o["dM"] - o["dM_AB"]) <= 1e-7 * o["dM"]
    assert abs(o["dM"] - (p["M_U"] - p["M_R"])) <= 1e-6 * o["dM"]
    assert o["dM"] >= max(o["dM_ch0"], o["dM_ch1"])                  # adding a relaxing channel cannot lower dM
    Yv = m.state(0.32, 30.0, o["Y"])
    assert abs(Yv["dmu"][0]) < 1e-8 and abs(Yv["dmu"][1]) < 1e-8


def test_polylog_F0():
    assert U._F(0.0) == pytest.approx(2299.03, abs=0.05)              # AH18: F(0) ~ 2300


def test_dU_full_phase_space_reduces_to_fermi_surface():
    """Above threshold, low T, NR matrix element: exact integral -> AH18 Eq. (9) (with E*_F)."""
    m = get_matter("IUFSU", "npe")
    n, T = 0.8, 0.3
    dn, dp, de = U.disps_at(m, n, T, m.equilibrium_T(n, T))
    fs = U.dU_rate_FS(dn, dp, de) * T ** 5
    for proc in ("nd", "ec"):
        assert U.dU_rate(proc, dn, dp, de, T, matrix="nr") / fs == pytest.approx(1.0, abs=0.01)


def test_mu_delta_reproduces_AHHZ_fig4_IUF():
    """Alford, Haber, Harris & Zhang (arXiv:2108.03324) Fig. 4, IUF: mu_Delta(3.5 n0, T = 1 MeV) ~ 4.9 MeV
    (read from the figure, +-0.5 MeV)."""
    m = get_matter("IUFSU", "npe")
    assert U.mu_delta(m, 3.5 * 0.16, 1.0) == pytest.approx(4.9, abs=0.6)
