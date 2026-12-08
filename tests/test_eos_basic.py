"""Phase 3 tests: free-gas limits, saturation properties, thermodynamic consistency, crust."""
import os
import numpy as np
import pytest
from scipy.integrate import quad
from via1.eos.fermi import rfg, rfg_mu_from_n, massless, massless_mu_from_n, fermi_nr, eta_from_F12
from via1.eos.constants import HBARC, PI2
from via1.eos.skyrme import Skyrme
from via1.eos.rmf import NLRMF, DDRMF, NL_PUBLISHED, DD2_PUBLISHED, family_member, N_FIX
from via1.eos.saturation import saturation, _S
from via1.eos import crust


# ------------------------------------------------------------------ free gases
def test_rfg_T0_limit():
    mu = np.array([0.6, 120.0, 600.0, 1000.0]); m = np.array([0.511, 0.511, 105.66, 800.0])
    a = rfg(mu, m, 0.0); b = rfg(mu, m, 0.02)
    for k in ("n", "P", "eps", "ns"):
        assert np.allclose(b[k], a[k], rtol=2e-6)


def test_rfg_thermo_consistency():
    mu = np.array([120.0, 600.0, 950.0]); m = np.array([0.511, 105.66, 939.0]); T = 7.0; h = 1e-3
    r = rfg(mu, m, T)
    s_fd = (rfg(mu, m, T + h)["P"] - rfg(mu, m, T - h)["P"]) / (2 * h)
    n_fd = (rfg(mu + h, m, T)["P"] - rfg(mu - h, m, T)["P"]) / (2 * h)
    assert np.allclose(s_fd, r["s"], rtol=1e-8)
    assert np.allclose(n_fd, r["n"], rtol=1e-8)
    assert np.allclose(r["eps"] + r["P"], mu * r["n"] + T * r["s"], rtol=1e-12)


def test_rfg_boltzmann_and_massless_limits():
    # nondegenerate: n = g (m T / 2 pi)^{3/2} e^{(mu-m)/T} (1 + 15T/8m + ...)
    m, T, mu = 939.0, 2.0, 900.0
    nB = 2 * (m * T / (2 * np.pi)) ** 1.5 * np.exp((mu - m) / T) / HBARC ** 3 * (1 + 15 * T / (8 * m))
    assert np.isclose(rfg(mu, m, T)["n"], nB, rtol=1e-5)
    # massless limit of the quadrature vs closed form (g = 2)
    r = rfg(50.0, 1e-6, 20.0); c = massless(50.0, 20.0, g=2.0)
    for k in ("n", "P", "eps", "s"):
        assert np.isclose(r[k], c[k], rtol=1e-9)


def test_inversions():
    mu = np.array([5.0, 120.0, 950.0]); m = np.array([0.511, 105.66, 939.0])
    n = rfg(mu, m, 10.0)["n"]
    assert np.allclose(rfg_mu_from_n(n, m, 10.0), mu, rtol=1e-12)
    nn = massless(-3.0, 15.0)["n"]
    assert np.isclose(massless_mu_from_n(nn, 15.0), -3.0, atol=1e-10)
    eta = np.array([-4.0, 0.0, 6.0, 50.0])
    F12, _, _, _ = fermi_nr(eta)
    ref = [quad(lambda x: x ** 0.5 / (1 + np.exp(x - e)), 0, 300, limit=200)[0] for e in eta]
    assert np.allclose(F12, ref, rtol=1e-10)
    assert np.allclose(eta_from_F12(F12), eta, atol=1e-11)


# ------------------------------------------------------------- saturation
def test_sly4_saturation():
    s = saturation(Skyrme())
    # Dutra et al. 2012 (arXiv:1202.3902) SLy4 row / standard SLy4 values
    assert abs(s["n0"] - 0.1595) < 1e-3 and abs(s["EA"] + 15.97) < 0.02
    assert abs(s["K"] - 229.9) < 0.5 and abs(s["J"] - 32.0) < 0.05
    assert abs(s["L"] - 45.9) < 0.2 and abs(s["Ksym"] + 119.7) < 1.0


@pytest.mark.parametrize("name", ["NL3", "IUFSU", "FSU2"])
def test_nl_saturation(name):
    s = saturation(NLRMF(name), (0.13, 0.175)); p = NL_PUBLISHED[name]
    assert abs(s["n0"] - p["n0"]) < 1.5e-3
    assert abs(s["EA"] - p["EA"]) < 0.05
    assert abs(s["K"] - p["K"]) < 1.0
    assert abs(s["J"] - p["J"]) < 0.1
    assert abs(s["L"] - p["L"]) < 0.3


def test_dd2_saturation():
    s = saturation(DDRMF(), (0.13, 0.175))
    assert abs(s["n0"] - DD2_PUBLISHED["n0"]) < 1e-4
    assert abs(s["EA"] - DD2_PUBLISHED["EA"]) < 0.02 and abs(s["K"] - DD2_PUBLISHED["K"]) < 0.3
    # curvature J, L = 31.67, 55.04 (commonly quoted DD2 values); the PNM-SNM slope ~ 57.9 of the paper
    assert abs(s["J"] - 31.67) < 0.05 and abs(s["L"] - 55.04) < 0.2
    assert abs(s["L_pnm"] - DD2_PUBLISHED["L_paper"]) < 0.5


def test_family_keeps_snm_and_S_at_kF115():
    b = NLRMF("FSU2"); m = family_member("FSU2", 0.04)
    sb, sm = saturation(b, (0.13, 0.175)), saturation(m, (0.13, 0.175))
    for k in ("n0", "EA", "K"):
        assert abs(sb[k] - sm[k]) < 1e-6 * (1 + abs(sb[k]))
    assert abs(float(_S(b, N_FIX)) - float(_S(m, N_FIX))) < 1e-6     # brentq tolerance on g_rho^2
    assert sm["L"] < sb["L"] - 50


# --------------------------------------------------- thermodynamic consistency
MODELS = [Skyrme(), Skyrme(dL=60.0), NLRMF("IUFSU"), NLRMF("NL3"), DDRMF()]


@pytest.mark.parametrize("mod", MODELS, ids=lambda m: m.name)
def test_pressure_from_energy_T0(mod):
    # P = n^2 d(eps/n)/dn at fixed x, and mu_q = d eps / d n_q
    for n, x in ((0.16, 0.5), (0.3, 0.1), (0.5, 0.03)):
        h = 1e-4 * n
        e = lambda nn: mod.nucleons(nn * (1 - x), nn * x, 0.0)["eps"] / nn
        P_fd = n ** 2 * (-e(n + 2 * h) + 8 * e(n + h) - 8 * e(n - h) + e(n - 2 * h)) / (12 * h)
        r = mod.nucleons(n * (1 - x), n * x, 0.0)
        assert abs(P_fd - r["P"]) < 1e-6 * (abs(r["P"]) + 1)
        nn0, np0 = n * (1 - x), n * x
        dn = 1e-5
        mun = (mod.nucleons(nn0 + dn, np0, 0.0)["eps"] - mod.nucleons(nn0 - dn, np0, 0.0)["eps"]) / (2 * dn)
        mup = (mod.nucleons(nn0, np0 + dn, 0.0)["eps"] - mod.nucleons(nn0, np0 - dn, 0.0)["eps"]) / (2 * dn)
        assert abs(mun - r["mu_n"]) < 1e-5 and abs(mup - r["mu_p"]) < 1e-5


@pytest.mark.parametrize("mod", [Skyrme(), NLRMF("IUFSU"), DDRMF()], ids=lambda m: m.name)
def test_free_energy_derivatives_finite_T(mod):
    # f = eps - T s ; mu_q = df/dn_q |_T ; s = -df/dT |_n ; Euler P = sum mu n - f
    nn0, np0, T = 0.27, 0.05, 12.0
    f = lambda a, b, t: (lambda r: r["eps"] - t * r["s"])(mod.nucleons(a, b, t))
    r = mod.nucleons(nn0, np0, T)
    d = 1e-5; dT = 1e-3
    mun = (f(nn0 + d, np0, T) - f(nn0 - d, np0, T)) / (2 * d)
    mup = (f(nn0, np0 + d, T) - f(nn0, np0 - d, T)) / (2 * d)
    s = -(f(nn0, np0, T + dT) - f(nn0, np0, T - dT)) / (2 * dT)
    assert abs(mun - r["mu_n"]) < 2e-5 and abs(mup - r["mu_p"]) < 2e-5
    assert abs(s - r["s"]) < 1e-7 * (1 + r["s"]) + 1e-9
    assert abs(r["P"] - (r["mu_n"] * nn0 + r["mu_p"] * np0 - (r["eps"] - T * r["s"]))) < 1e-10


# ------------------------------------------------------------------ crust
def test_crust_read2009():
    c = crust.crust_of_rho(np.array([2.6278e12]))
    P_cgs = c["P"][0] * 1.602176634e33
    assert 2.0e30 < P_cgs < 3.0e30                  # neutron drip ~ 2.5e30 dyn/cm^2 for SLy
    r = np.array(crust.RHO_DIV)
    lo = crust.crust_of_rho(r * (1 - 1e-12)); hi = crust.crust_of_rho(r * (1 + 1e-12))
    # Read et al. tabulate K_i, rho_i rounded to 6 digits: P is continuous only to ~1e-4; eps exactly (a_i)
    assert np.allclose(lo["P"], hi["P"], rtol=2e-4) and np.allclose(lo["eps"], hi["eps"], rtol=1e-9)
