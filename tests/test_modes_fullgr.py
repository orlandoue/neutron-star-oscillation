"""Tests for the full-GR polar solver (src/via1/modes/fullgr.py) and its validation checks.

Benchmark star: Gamma=2, K=100, rho_c=1.28e-3 (G=c=Msun=1), M=1.400 Msun.  Published full-GR l=2
f-mode: 1.579 kHz, tau = 298 ms (linear theory, quoted by Rosofsky et al., PRD 99, 084024 (2019),
arXiv:1812.06126); 1583.7 Hz, tau = 0.268 s (1D perturbative time-domain fit, Baiotti et al.,
PRD 79, 024002 (2009), arXiv:0808.4002).
"""
import types

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from via1.modes.core import PolytropeEoS, MSUN_KM, freq_kHz, C_KM_S
from via1.modes.fast import make_star, Background, radial_shoot, real_roots
from via1.modes.fullgr import FullGRPolar, find_fmode, tidal_love, chan2014_Momega

RHOC = 1.28e-3 / MSUN_KM**2


@pytest.fixture(scope="module")
def poly():
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2)
    st = make_star(eos, eos.K * RHOC**2, npts=2001)
    p = FullGRPolar(st)
    w, res = find_fmode(p, "U")
    return st, p, w, res


def test_fullgr_fmode_benchmark(poly):
    st, p, w, res = poly
    assert res < 1e-9
    f = freq_kHz(w.real)
    tau = 1 / (w.imag * C_KM_S)
    assert f == pytest.approx(1.579, rel=2e-3)      # Rosofsky et al. 2019 (linear theory)
    assert f == pytest.approx(1.5837, rel=5e-3)     # Baiotti et al. 2009 (1D time domain)
    assert tau == pytest.approx(0.298, rel=0.03)


def test_fullgr_below_cowling(poly):
    """The relativistic Cowling f-mode of the same star is higher (1.883 kHz in this repo)."""
    st, p, w, _ = poly
    from via1.modes.fast import cowling_shoot
    bg = Background(st)
    rc = real_roots(lambda x: cowling_shoot(bg, x, 2, "U"), np.linspace(0.3 / st.R, 0.9 / st.R, 60))
    assert freq_kHz(rc[0]) > 1.15 * freq_kHz(w.real)


def test_universal_relation_polytrope(poly):
    st, p, w, _ = poly
    lv = tidal_love(st)
    assert st.M * w.real == pytest.approx(chan2014_Momega(lv["Lambda"]), rel=0.01)


def test_love_newtonian_limit():
    """n=1 Newtonian k2 = (15 - pi^2)/(2 pi^2): linear extrapolation C -> 0 from C = 0.002, 0.006
    (the closed-form k2(y, C) cancels catastrophically for C < 1e-3)."""
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2)
    pts = []
    for rc in (1e-5, 3e-5):
        st = make_star(eos, eos.K * (rc / MSUN_KM**2) ** 2, npts=2001)
        pts.append((st.M / st.R, tidal_love(st)["k2"]))
    (c1, k1), (c2, k2) = pts
    k0 = k1 - c1 * (k2 - k1) / (c2 - c1)
    assert k0 == pytest.approx((15 - np.pi**2) / (2 * np.pi**2), rel=5e-3)


def test_zerilli_transformation_vacuum():
    """Integrate the vacuum limit of the LD equations for (H1, K) and, independently, the Zerilli
    equation; the metric->Zerilli map used in fullgr.py must commute with the evolution."""
    Mt, l, L, w = 2.0, 2, 6, 0.05
    fake = types.SimpleNamespace(st=types.SimpleNamespace(M=Mt), l=l)
    toZ = lambda r, H1, K: FullGRPolar.zerilli_from_metric(fake, r, H1, K)
    Vz = lambda r: FullGRPolar.zerilli_potential(fake, r)

    def ld(r, y):
        H1, K = y
        el, enu = 1 / (1 - 2 * Mt / r), 1 - 2 * Mt / r
        H0 = (-(0.5 * L * Mt - w**2 * r**3) * H1
              + (0.5 * (l + 2) * (l - 1) * r - w**2 * r**3 / enu - el * Mt * (3 * Mt - r) / r) * K) / (
            3 * Mt + 0.5 * (l + 2) * (l - 1) * r)
        dnu = 2 * Mt / (r * (r - 2 * Mt))
        return [(-(l + 1 + 2 * Mt * el / r) * H1 + el * (H0 + K)) / r,
                H0 / r + 0.5 * L * H1 / r - ((l + 1) / r - 0.5 * dnu) * K]

    def zer(r, y):
        f = 1 - 2 * Mt / r
        return [y[1] / f, (Vz(r) - w**2) * y[0] / f]
    r0, r1, y0 = 10.0, 40.0, [1.0, 0.3]
    a = solve_ivp(ld, [r0, r1], y0, rtol=1e-11, atol=1e-14).y[:, -1]
    b = solve_ivp(zer, [r0, r1], list(toZ(r0, *y0)), rtol=1e-11, atol=1e-14).y[:, -1]
    assert np.allclose(toZ(r1, *a), b, rtol=1e-7)


def test_tracker_residual_realistic():
    """Realistic-profile radial tracker: converged residual, branch continuity, node count, exact
    identity and the rigorous a-posteriori bound for one relaxation time (SLy4, 1.4 Msun, F)."""
    from via1.modes.run_dissipative_realistic import (load_eos, find_mmax, nc_for_mass, star_nc, track,
                                                      exact_bound, nodes, eig, c_eps)
    t, eos = load_eos("SLy4")
    nc_max, _ = find_mmax(t, eos)
    st = star_nc(t, eos, nc_for_mass(t, eos, 1.4, nc_max), 2001)
    bg = Background(st)
    wU = real_roots(lambda x: radial_shoot(bg, x, "U"), np.linspace(0.05 / st.R, 1.2 / st.R, 120))[0]
    deb = ("debye", [1.0 / wU], [1.0])
    w, res, res_max, ovl, xi = track(bg, wU, deb)
    assert res < 1e-10 and res_max < 1e-10
    assert ovl > 0.99
    assert nodes(xi) == nodes(eig(bg, wU, "U")[1]) == 0
    ex = exact_bound(bg, w, deb)
    assert ex["identity_rel_err"] < 1e-4
    Qt = (w**2).imag / (w**2).real
    assert 0 < Qt <= c_eps(w.imag / w.real) * ex["B_exact"]


def test_boundary_term_negligible():
    """Surface boundary term of the radial energy identity, tabulated EoS with crust."""
    from via1.modes.run_dissipative_realistic import load_eos, find_mmax, nc_for_mass, star_nc
    from via1.modes.run_boundary_term import analyse
    t, eos = load_eos("SLy4")
    nc_max, _ = find_mmax(t, eos)
    st = star_nc(t, eos, nc_for_mass(t, eos, 1.4, nc_max), 2001)
    bg = Background(st)
    wR = real_roots(lambda x: radial_shoot(bg, x, "R"), np.linspace(0.05 / st.R, 1.2 / st.R, 120))[0]
    a = analyse(bg, wR, "R")
    assert abs(a["B_R_re"]) < 1e-10
    assert abs(a["resid_total_re"]) < 1e-4
