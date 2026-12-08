"""Rev3: self-consistent oscillator with back-reaction; window (ring-down) bound; BDNK symbolic response."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from via1.bounds.backreaction import Model, periodic_orbit, fourier_diag, eta_bound, ringdown, RTOL, ATOL
from via1.bounds.bdnk import checks


def _driven(law, lam, dM, g, Om, k=3.0):
    m = Model(dM, g, law, lam=lam, k=k, Om=Om)
    Mw = m.MR + dM * 1j * Om / (g + 1j * Om)
    m.f = abs(Mw - Om ** 2)
    z0, ok, _ = periodic_orbit(m)
    assert ok
    return m, fourier_diag(m, z0), Mw


def test_linear_law_matches_debye():
    m, d, Mw = _driven("linear", 1.0, 0.3, 0.7, 0.9)
    assert d["A1"] == pytest.approx(1.0, rel=1e-8)
    assert d["W"] == pytest.approx(np.pi * Mw.imag, rel=1e-7)
    assert d["H"] == pytest.approx(1.0, abs=1e-8)


def test_nonlinear_driven_energy_balance_sphere_and_harmonic_bound():
    dM, Om = 0.3, np.sqrt(0.7)
    m, d, _ = _driven("murca", 30.0, dM, 1.0, Om)
    assert d["W"] == pytest.approx(d["W_input"], rel=1e-6)
    assert d["ratio_sphere"] <= 1 + 1e-9
    eta, Hb = eta_bound(dM, Om)
    assert eta < 1 and 1.0 <= d["H"] <= Hb


def test_eta_bound_formula():
    eta, Hb = eta_bound(0.15, 1.0)
    assert eta == pytest.approx(0.05)
    assert Hb == pytest.approx(np.sqrt(1 - 0.75 * 0.05 ** 2) / (1 - 0.05 ** 2))
    assert Hb - 1 < 5 / 8 * eta ** 2 * 1.01


def test_window_identity_and_bound():
    m = Model(0.3, 1.0, "exp", lam=8.0)
    rows, E0 = ringdown(m, ncyc=6)
    for r in rows:
        assert r["Dc"] == pytest.approx(r["dE"], rel=1e-7, abs=1e-12)
        assert r["ratio_window"] <= 1 + 1e-6
        # (the bare periodic sphere quantity is NOT a bound on a non-periodic window; only the window bound is)
    # exact identity D = a<w, s-c> + boundary terms on the first cycle
    z0 = np.array([1.0, 0.0, 1.0, 0.0])
    t1 = rows[0]["Tc"]
    tt = np.linspace(0, t1, 4001)
    sol = solve_ivp(m.rhs, (0, t1), z0, method="Radau", rtol=RTOL, atol=ATOL, jac=m.jac, t_eval=tt)
    q, p, y, D = sol.y
    u = y - q
    w = -m.R(u) - 0.5 * p
    wt = np.full(tt.size, tt[1] - tt[0]); wt[0] *= 0.5; wt[-1] *= 0.5
    c = np.sum(wt * q) / t1
    sc = q - c
    lhs = D[-1]
    rhs = (m.a * np.sum(wt * w * sc) - m.a * (u[-1] * sc[-1] - u[0] * sc[0])
           - 0.25 * m.a * (sc[-1] ** 2 - sc[0] ** 2) - 0.5 * m.a * (u[-1] ** 2 - u[0] ** 2))
    assert lhs == pytest.approx(rhs, rel=1e-5)
    # sphere norm identity ||w||^2 = ||qdot||^2/4 - gamma*dPhi
    assert np.sum(wt * w ** 2) == pytest.approx(0.25 * np.sum(wt * p ** 2) - m.gamma * (m.Phi(u[-1]) - m.Phi(u[0])), rel=1e-5)


def test_bdnk_symbolic():
    out = checks()
    for k, v in out.items():
        if isinstance(v, bool):
            assert v, k
