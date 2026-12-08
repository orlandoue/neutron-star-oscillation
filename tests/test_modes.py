"""Tests for the GR mode solvers (src/via1/modes).

Benchmark: Gamma=2, K=100 polytrope, rho_c = 1.28e-3 (G=c=Msun=1): M = 1.400 Msun, R = 14.15 km;
radial F = 1.442 kHz, H1 = 3.955 kHz (Font et al. 2002, PRD 65 084024 -- values as quoted
widely for this test star).
"""
import numpy as np
import pytest

from via1.modes.core import PolytropeEoS, MSUN_KM, freq_kHz, tov, RadialProblem
from via1.modes.fast import Background, make_star, radial_shoot, cowling_shoot, real_roots, radial_integrals

RHOC = 1.28e-3 / MSUN_KM**2


@pytest.fixture(scope="module")
def star():
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2)
    return make_star(eos, eos.K * RHOC**2, npts=2001)


def test_tov_benchmark(star):
    assert star.M / MSUN_KM == pytest.approx(1.400, abs=2e-3)
    assert star.R == pytest.approx(14.15, abs=0.02)


def test_radial_benchmark(star):
    bg = Background(star)
    R = star.R
    roots = real_roots(lambda w: radial_shoot(bg, w), np.linspace(0.1 / R, 1.6 / R, 120))
    f = [freq_kHz(w) for w in roots[:2]]
    assert f[0] == pytest.approx(1.442, abs=3e-3)
    assert f[1] == pytest.approx(3.955, abs=5e-3)


def test_fast_matches_adaptive(star):
    """Vectorised RK4 residual agrees with the adaptive DOP853 shooting."""
    bg = Background(star)
    rp = RadialProblem(star, "U")
    w = 0.9 / star.R
    a = complex(radial_shoot(bg, np.array([w]))[0])
    b = complex(rp.shoot(w, rtol=1e-10))
    assert abs(a - b) < 1e-4


def test_cowling_grid_convergence():
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2)
    fs = []
    for N in (1001, 2001):
        st = make_star(eos, eos.K * RHOC**2, npts=N)
        bg = Background(st)
        R = st.R
        r = real_roots(lambda w: cowling_shoot(bg, w, 2), np.linspace(0.3 / R, 0.9 / R, 40))
        fs.append(freq_kHz(r[0]))
    assert abs(fs[0] - fs[1]) < 1e-3 * fs[1]


def test_frozen_stiffer_than_equilibrium():
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2, dM_frac=0.3)
    st = make_star(eos, eos.K * RHOC**2, npts=1001)
    bg = Background(st)
    R = st.R
    g = np.linspace(0.1 / R, 1.2 / R, 80)
    wU = real_roots(lambda w: radial_shoot(bg, w, "U"), g)[0]
    wR = real_roots(lambda w: radial_shoot(bg, w, "R"), g)[0]
    assert wU > wR


def test_no_relaxation_no_bound(star):
    bg = Background(star)
    R = star.R
    w = real_roots(lambda w: radial_shoot(bg, w), np.linspace(0.1 / R, 1.2 / R, 60))[0]
    out = radial_integrals(bg, w, "U")
    assert out["Qinv_bound"] == pytest.approx(0.0, abs=1e-14)
    assert out["Fc"] > 0
