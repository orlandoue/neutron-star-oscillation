"""Theorem A: analytic limits, random spectra, counterexamples, Onsager mixtures."""
import numpy as np
import pytest

from via1.bounds.linear import (debye, tan_bound, max_over_w, havriliak_negami, inertial, coupled_channels,
                                coupled_debye_decomposition, kk_sum_rule, hn_distribution)


def test_single_debye_equality():
    MR, dM = 1.0, 0.4
    im, w = max_over_w(lambda w: np.imag(debye(w, MR, [dM], [1.0])))
    assert im == pytest.approx(dM / 2, rel=1e-10) and w == pytest.approx(1.0, rel=1e-6)
    tn, w2 = max_over_w(lambda w: np.imag(debye(w, MR, [dM], [1.0])) / np.real(debye(w, MR, [dM], [1.0])))
    assert tn == pytest.approx(tan_bound(MR, MR + dM), rel=1e-10)
    assert w2 == pytest.approx(np.sqrt(MR / (MR + dM)), rel=1e-6)


def test_random_spectra_bound():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = rng.integers(1, 8)
        wts = rng.random(n) * 10 ** rng.uniform(-2, 1); tau = 10 ** rng.uniform(-2, 2, n)
        f = lambda w: debye(w, 1.0, wts, tau)
        im, _ = max_over_w(lambda w: np.imag(f(w)), -4, 4, 800)
        tn, _ = max_over_w(lambda w: np.imag(f(w)) / np.real(f(w)), -4, 4, 800)
        assert im <= wts.sum() / 2 * (1 + 1e-12)
        assert tn <= tan_bound(1.0, 1 + wts.sum()) * (1 + 1e-12)


def test_disk():
    rng = np.random.default_rng(1)
    wts = rng.random(5); tau = 10 ** rng.uniform(-2, 2, 5)
    M = debye(np.logspace(-3, 3, 500), 1.0, wts, tau)
    c, r = 1 + wts.sum() / 2, wts.sum() / 2
    assert np.all(np.abs(M - c) <= r * (1 + 1e-12))


def test_counterexamples_exceed():
    MR, MU = 1.0, 1.5
    im, _ = max_over_w(lambda w: np.imag(inertial(w, MR, MU, 1.0, 0.1)))
    assert im > 10 * (MU - MR) / 2
    im, _ = max_over_w(lambda w: np.imag(havriliak_negami(w, MR, MU, 1.0, 1.5, 1.0)))
    assert im == pytest.approx((MU - MR) / 2 * np.tan(np.pi * 1.5 / 4), rel=1e-8)
    L = np.array([[1.0, 3.0], [-3.0, 1.0]])
    im, _ = max_over_w(lambda w: np.imag(coupled_channels(w, MR, np.eye(2), L, np.array([np.sqrt(0.5), 0]))), -3, 3, 800)
    assert im == pytest.approx(0.5 / 2 * np.sqrt(10), rel=1e-6)


def test_kk_sum_rule():
    MR, MU = 1.0, 1.5
    assert kk_sum_rule(lambda w: inertial(w, MR, MU, 1.0, 0.3)) == pytest.approx(MU - MR, rel=1e-6)
    assert kk_sum_rule(lambda w: debye(w, MR, [0.2, 0.3], [0.1, 10.0])) == pytest.approx(0.5, rel=1e-6)


def test_onsager_mixture_is_debye():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(3, 3)); G = A @ A.T + 0.1 * np.eye(3)
    B = rng.normal(size=(3, 3)); L = B @ B.T
    b = rng.normal(size=3)
    lam, m = coupled_debye_decomposition(G, L, b)
    assert np.all(lam >= -1e-12) and np.all(m >= 0) and m.sum() == pytest.approx(b @ G @ b)
    ws = np.logspace(-2, 2, 9)
    M1 = coupled_channels(ws, 1.0, G, L, b)
    M2 = 1.0 + np.array([np.sum(m * 1j * w / (1j * w + lam)) for w in ws])
    assert np.max(np.abs(M1 - M2)) < 1e-9


def test_hn_density_sign():
    lx = np.linspace(-30, 30, 4001)
    assert hn_distribution(lx, 0.6, 1.5).min() >= -1e-12       # alpha*gamma = 0.9 <= 1
    assert hn_distribution(lx, 0.6, 2.0).min() < -1e-4         # alpha*gamma = 1.2 > 1
