"""QNM normalisation of the full-GR f-mode.

Checks on the benchmark Gamma=2, K=100, rho_c=1.28e-3 polytrope:
  * the Martel-Poisson Zerilli-Moncrief function (PRD 71, 104003, Eq. 4.23) reconstructed from the LD metric
    functions equals -Z (Z = the LD-normalised Zerilli function of fullgr.py) at every exterior radius;
  * the normaliser from GW energy balance (Martel-Poisson flux, Eq. 6.16) agrees with the response-based R_E;
  * the bilinear (unconjugated) norm is the same for real and imaginary modulus perturbations (holomorphy).
"""
import numpy as np
import pytest

from via1.modes.core import PolytropeEoS, MSUN_KM
from via1.modes.fast import make_star
from via1.modes.fullgr import FullGRPolar, find_fmode
from via1.modes.qnm_norm import bump, bilinear_norm, flux_norm, psi_over_Z


@pytest.fixture(scope="module")
def bench():
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2, dM_frac=0.3)
    st = make_star(eos, eos.K * (1.28e-3 / MSUN_KM**2) ** 2, npts=2001)
    p = FullGRPolar(st)
    w0, _ = find_fmode(p, "R")
    ef = p.eigenfunction(w0, "R")
    Kfl = p.mode_integrals(w0, ef, "R")["Kfl"]
    return st, p, w0, ef, Kfl


def test_psi_over_Z_constant(bench):
    st, p, w0, ef, Kfl = bench
    H1, K = p.interior(np.array([w0]), "R")
    Z0, Zs0 = p.zerilli_from_metric(st.R, H1[0], K[0])
    rat = psi_over_Z(p, w0, [st.R, 2 * st.R, 7 * st.R, 25 * st.R], Z0, Zs0)
    assert np.allclose(rat, -1.0, atol=1e-9)
    # also off the QNM (arbitrary complex frequency)
    w = 0.9 * w0 + 3e-4j * w0.real
    H1, K = p.interior(np.array([w]), "R")
    Z0, Zs0 = p.zerilli_from_metric(st.R, H1[0], K[0])
    assert np.allclose(psi_over_Z(p, w, [st.R, 5 * st.R], Z0, Zs0), -1.0, atol=1e-9)


def test_flux_normaliser_matches_response(bench):
    st, p, w0, ef, Kfl = bench
    fl = flux_norm(p, w0)
    g = bump(p.bg, st.R, "uniform")
    Ni, dw2, na = bilinear_norm(p, w0, ef, g, kind="imag")
    R_E = dw2.imag * Kfl / na
    assert R_E == pytest.approx(1.1538, abs=2e-3)
    assert Kfl / fl["N_flux"] == pytest.approx(R_E, rel=1e-3)
    Nr, _, _ = bilinear_norm(p, w0, ef, g, kind="real")
    assert abs(Ni / Nr - 1) < 1e-4
    assert abs(np.angle(Ni)) < 10 * w0.imag / w0.real
