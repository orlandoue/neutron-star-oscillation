"""Travelling m=2 waves: test time averages and the instantaneous quadrupole."""
import numpy as np
import pytest

from via1.remnant.bar_compression import angular_weights, damping
from via1.modes.core import C_KM_S


def test_angular_weights_against_real_wave():
    # Explicitly integrate the real wave over phase at fixed time. For a
    # travelling pattern this is also its time average at fixed azimuth.
    r = np.array([0.2, 0.7, 1.0])
    sigma = lambda v: 1 + v**2
    mu, w = np.polynomial.legendre.leggauss(16)
    s = np.sqrt(1 - mu**2)[:, None]
    phi = 2 * np.pi * np.arange(32) / 32
    y = s**2 * np.cos(2 * phi)
    grad_sq = (2 * s * mu[:, None] * np.cos(2 * phi))**2 + (2 * s * np.sin(2 * phi))**2
    phase_integral = lambda z: 2 * np.pi * np.dot(w, z.mean(axis=1))
    a1, a2, a3 = angular_weights(r, sigma)
    for i, radius in enumerate(r):
        freq = sigma(radius * s)
        assert a1[i] / 2 == pytest.approx(phase_integral(freq * y**2))
        assert a2[i] / 2 == pytest.approx(phase_integral(freq**2 * y**2))
        assert a3[i] / 2 == pytest.approx(phase_integral(freq**2 * grad_sq))


def test_uniform_pattern_power_and_times():
    # Unit ball, unit radial amplitudes and enthalpy. Integrate the radial
    # powers analytically to distinguish quadrupole and dissipation weights.
    r = np.linspace(1e-10, 1, 10001)
    ones, zeros = np.ones_like(r), np.zeros_like(r)
    fm = dict(r=r, Dn_lag=ones, h=ones, deps=ones, lam=zeros, nu=zeros, xr=ones, V=zeros)
    op, sig = 0.7, 0.8
    result = damping(fm, lambda v: sig * np.ones_like(v), op, ones)
    power = sig / 4 * (32 * np.pi / 15) / 3
    quad = (16 * np.pi / 15) / 5
    gw = 32 / 5 * op**6 * quad**2
    assert result["LGW_over_Edot"] == pytest.approx(gw / power, rel=1e-7)
    for frame, omega in (("in", 2 * op), ("sig", sig)):
        twice_energy = omega**2 * (32 * np.pi / 15) / 3
        for tag, loss in (("tau", power), ("tauGW", gw)):
            expected = 1e3 * twice_energy / loss / C_KM_S
            assert result[f"{tag}_{frame}_ms"] == pytest.approx(expected, rel=1e-7)


def test_bar_frequency_sensitivity():
    """Check the published grid separately in the band used for GW estimates."""
    import csv
    from via1.provenance import RESULTS

    table = RESULTS / "remnant_rev5_bar_backgrounds.csv"
    if not table.exists():
        pytest.skip("create the background grid with via1.remnant.rev5_bar")
    with table.open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    for profile, n_below, gr_min, cow_min in (
        ("own", 1, 87.7993, 4.58055), ("envelope", 64, 74.0120, 2.19106)
    ):
        rs = [r for r in rows if r["dM_profile"] == profile]
        assert len(rs) == 1242
        assert sum(float(r["LGW_over_Edot_Cow"]) < 1 for r in rs) == n_below
        band = [r for r in rs if 2.5 <= float(r["f2_kHz"]) <= 3.5]
        assert len(band) == 552
        for suffix, expected in (("GR", gr_min), ("Cow", cow_min)):
            assert min(float(r["LGW_over_Edot_" + suffix]) for r in band) == pytest.approx(expected, rel=1e-3)
