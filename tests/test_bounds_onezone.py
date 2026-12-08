"""Theorem B numerics: solvers vs exact linear result, convergence order, bounds, consistency."""
import numpy as np
import pytest

from via1.bounds.collocation import periodic_orbit_colloc, periodic_orbit_colloc_vec
from via1.bounds.onezone import periodic_orbit, sine
from via1.bounds.theory import (linear_W, sphere_factor, sphere_factor_exp, multiharmonic_sphere,
                                multiharmonic_linear_ceiling, area_bound)
from via1.bounds.rate_laws import murca, LAWS
from via1.bounds.scan import scan, factorised

S, SD = sine()


@pytest.mark.parametrize("g", [0.1, 1.0, 7.0])
def test_linear_exact(g):
    c = periodic_orbit_colloc(lambda u, th: g * u, S, SD, N=2000)
    assert float(c["W"]) == pytest.approx(linear_W(g), rel=2e-5)


def test_trapezoid_second_order():
    errs = []
    for N in [200, 400, 800]:
        c = periodic_orbit_colloc(lambda u, th: 0.4 * u, S, SD, N=N)
        errs.append(abs(float(c["W"]) - linear_W(0.4)))
    assert 3.5 < errs[0] / errs[1] < 4.5 and 3.5 < errs[1] / errs[2] < 4.5


def test_shooting_equals_collocation():
    R = lambda u, th: 0.5 * murca(10 * u) / 10
    o = periodic_orbit(R, S, SD, N=600)
    c = periodic_orbit_colloc(R, S, SD, N=600)
    assert float(o["W"]) == pytest.approx(float(c["W"]), abs=1e-10)
    assert abs(float(c["W"]) - float(c["W2"])) < 1e-4      # W = oint u R (identity), O(h^2)


@pytest.mark.parametrize("name", ["x+x^3", "mUrca suprathermal", "exp(x)-1", "|x|^3 sgn x", "tanh"])
def test_theorem_B_laws(name):
    out = scan(factorised(LAWS[name][0]), np.array([0.3, 3.0, 30.0]), N=600, lg_range=(-3, 3), n0=19, refine=2)
    assert np.all(out["ratio"] <= 1 + 1e-4)


def test_state_dependent_K2_bound_and_violation():
    # symmetric modulation exceeds W_lin but respects the sphere factor K2 (Theorem B')
    mod = lambda th: np.exp(1.0 * (2 * np.sin(th) ** 2 - 1))
    out = scan(lambda G, P: (lambda u, th: G * mod(th) * u), np.array([1.0]), N=800, lg_range=(-2, 2), n0=21)
    r = float(out["ratio"][0])
    assert 1.3 < r <= sphere_factor(mod)
    # exponential monotone modulation: closed form of K2
    assert float(sphere_factor_exp(np.array([1.0]))[0]) == pytest.approx(
        sphere_factor(lambda th: np.exp(np.sin(th))), rel=1e-10)


def test_geometric_ceiling():
    th = np.linspace(0, 2 * np.pi, 10001)
    assert area_bound(np.sin(th[:-1])) == pytest.approx(4.0, rel=1e-6)


def test_multiharmonic_ordering():
    A = np.array([1.0, 0.5])
    assert multiharmonic_linear_ceiling(A) <= multiharmonic_sphere(A)


def test_coupled_linear_matches_response():
    from via1.bounds.linear import coupled_channels
    G = np.array([[[2.0, 0.3], [0.3, 1.0]]]); L = np.array([[1.0, 0.2], [0.2, 0.5]]); b = np.array([[0.7, -0.4]])
    r = periodic_orbit_colloc_vec(lambda mu, th: np.einsum("ij,bnj->bni", L, mu), G, b, N=1500)
    M = coupled_channels(1.0, 0.0, G[0], L, b[0])[0]
    assert float(r["W"][0]) == pytest.approx(np.pi * M.imag, rel=1e-5)
    assert float(r["W"][0]) <= 0.5 * np.pi * float(b[0] @ G[0] @ b[0])
