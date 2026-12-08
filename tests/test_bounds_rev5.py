"""convention dependence of K_2 < 1."""
import numpy as np
import pytest
from via1.bounds.rev5_k2_convention import cycle, K2_exp_float, _series_N, ceiling_factor, _grid
from via1.bounds.k2_power import K2_mp


@pytest.mark.parametrize("Q,ref_pow,ref_exp,ref_mix", [(2.7, 0.9774, 1.0031, 1.022), (4.7, 0.9969, 1.0257, 1.058)])
def test_reference_numbers(Q, ref_pow, ref_exp, ref_mix):
    A = 0.3
    assert cycle("lin", Q, A, "lin")["R"] == pytest.approx(ref_pow, abs=1e-4)
    assert cycle("log", Q, A, "log")["R"] == pytest.approx(ref_exp, abs=1e-4)
    assert cycle("lin", Q, A, "log")["R"] == pytest.approx(ref_mix, abs=1e-3)


def test_spectral_quadrature_matches_mp_and_bessel():
    assert cycle("lin", 3.3, 0.25, "lin")["K2"] == pytest.approx(float(K2_mp(3.3, 0.25)), rel=1e-12)
    assert cycle("log", 3.3, 0.25, "log")["K2"] == pytest.approx(K2_exp_float(3.3 * 0.25), rel=1e-12)


def test_split_R_equals_K2_times_H_and_H_ge_1():
    for kind in ("lin", "log"):
        for conv in ("lin", "log"):
            c = cycle(kind, 4.0, 0.3, conv)
            assert c["R"] == pytest.approx(c["K2"] * c["H"], rel=1e-12)
            assert c["H"] >= 1 - 1e-12


def test_constant_gamma_harmonic_is_one():
    t = _grid(512)
    c = ceiling_factor(0.2 * np.sin(t), 0.2 * np.cos(t), np.ones_like(t), t)
    assert c["R"] == pytest.approx(1.0, abs=1e-13)


def test_series_coefficients_nonnegative_and_leading():
    from fractions import Fraction
    N, _ = _series_N(16)
    assert N[0] == 0 and N[1] == 0 and N[2] == Fraction(1, 64)
    assert all(c >= 0 for c in N[2:])
    k = 0.3
    assert K2_exp_float(k) - 1 == pytest.approx(k ** 4 / 128, rel=2e-2)


def test_arb_certificate_exponential():
    import flint  # noqa: F401  (required: python-flint, see requirements.lock)
    from via1.bounds.rev5_k2_convention import certify_exp
    r = certify_exp(kmax="1.44", ncell=48)
    assert r["K2_gt1_all"] and 1.0277 < r["K2_upper"] < 1.0285
