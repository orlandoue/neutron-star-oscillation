"""K_2 for (1+A sin)^q (series, closed forms, interval proof) and the
sharpness sequence of the 8/pi ceiling."""
import mpmath as mp
import numpy as np
import pytest

from via1.bounds import k2_power as kp
from via1.bounds import sharpness as sh
from via1.bounds.theory import sphere_factor


@pytest.mark.parametrize("q,A", [(1.6, 0.1), (3.0, 0.25), (4.8, 0.3), (2.5, 0.6)])
def test_K2_quadrature_matches_grid_and_hypergeometric(q, A):
    k_mp = float(kp.K2_mp(q, A))
    assert k_mp == pytest.approx(sphere_factor(lambda th: (1 + A * np.sin(th)) ** q), rel=1e-9)
    assert k_mp == pytest.approx(float(kp.K2_hyp(q, A)), rel=1e-12)


@pytest.mark.parametrize("q", [1.6, 3.3, 4.8])
def test_small_A_expansion(q):
    for A in (0.01, 0.02):
        err = float(kp.K2_mp(q, A, dps=40)) - kp.K2_series(q, A)
        assert abs(err) < 30 * A ** 6       # |c6(q)| < 20 on [1.6, 4.8]
    assert kp.c2(q) < 0


def test_series_coefficients_reproduce_P():
    q, A = 3.7, 0.27
    c = kp.series_coefficients(q, 80, mode="mp")
    P = sum(c["P"][j] * mp.mpf(A) ** j for j in range(81))
    K2 = kp.K2_mp(q, A)
    g0 = sum(c["g0"][j] * mp.mpf(A) ** j for j in range(81))
    assert float(P) == pytest.approx(float(g0 * (1 - K2 ** 2)), rel=1e-12)
    assert abs(float(c["P"][0])) < 1e-25 and float(c["P"][2]) == pytest.approx(q / 4)


@pytest.mark.parametrize("qint", [(4.0, 4.0), (4.79, 4.8), (1.6, 1.61)])
def test_P1_enclosure_contains_true_value(qint):
    enc = kp.P1Enclosure(list(qint) if qint[0] != qint[1] else qint[0], K=30, rho=0.6, Amax=0.3)
    for q in {qint[0], 0.5 * (qint[0] + qint[1]), qint[1]}:
        for A in (0.05, 0.2, 0.3):
            z = A * A
            true = (1 - kp.K2_mp(q, A) ** 2) * _g0(q, A) / z
            box = enc.P1(z, z)
            assert box.a <= true <= box.b


def _g0(q, A):
    return mp.quad(lambda t: (1 + A * mp.sin(t)) ** q, [0, mp.pi, 2 * mp.pi]) / (2 * mp.pi)


def test_certify_small_box():
    r = kp.certify_box(4.75, 4.8, Amax=0.3, nq0=5, nz=40)
    assert r["ok"] and r["K2_lower"] > 0.98


def test_certify_box_fails_beyond_Astar():
    # A = 0.31 > A*(4.8) = 0.30225: the proof must NOT go through
    r = kp.certify_box(4.79, 4.8, Amax=0.31, nq0=1, nz=40, max_depth=2)
    assert not r["ok"]


def test_certify_Astar_q48():
    a = kp.Astar_mp(4.8)
    assert float(a) == pytest.approx(0.3022506, abs=1e-6)
    c = kp.certify_Astar(4.8, a)
    assert c["ok"]


@pytest.mark.parametrize("n", [1, 4, 16, 64])
def test_sharpness_exact_within_proven_bound(n):
    W, _ = sh.W_exact(n)
    assert 0 <= 4 - float(W) <= sh.error_bound(n)


def test_sharpness_exact_vs_quadrature_ode():
    from scipy.integrate import solve_ivp
    n = 3
    d, G, e = sh.params(n)
    W, y0 = sh.W_exact(n)
    f = lambda t, Y: [-sh.gamma_n(t, n) * (Y[0] - np.sin(t)), -Y[0] * np.cos(t)]
    t0 = np.pi / 2 - d
    brk = [t0, np.pi / 2 + d, 3 * np.pi / 2 - d, 3 * np.pi / 2 + d, 5 * np.pi / 2 - d]
    Y = [float(y0), 0.0]
    for a, b in zip(brk[:-1], brk[1:]):
        Y = solve_ivp(f, (a + 1e-15, b - 1e-15), Y, method="Radau", rtol=1e-11, atol=1e-13).y[:, -1]
    assert Y[0] == pytest.approx(float(y0), abs=1e-8)
    assert Y[1] == pytest.approx(float(W), abs=1e-7)


def test_sharpness_onezone_converges():
    W, _ = sh.W_exact(2)
    Wo, res = sh.W_onezone(2, N=4000)
    assert abs(Wo - float(W)) < 2e-3 and res < 1e-9


def test_counter_c_maximum():
    for k in (0.5, 3.0, 10.0):
        w = np.linspace(1e-3, 60, 400001)
        p = 1j * w
        im = np.imag(p * (p + 1) / ((p + 1) ** 2 + k * k))
        assert im.max() <= 0.5 * np.sqrt(1 + k * k) * (1 + 1e-12)
        assert w[np.argmax(im)] == pytest.approx(np.sqrt(1 + k * k), abs=1e-3)
