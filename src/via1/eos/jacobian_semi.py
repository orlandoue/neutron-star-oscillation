"""Semi-analytic Jacobian of F = (P, s/n, dmu_1..k) w.r.t. (n, T, Y_1..k) for via1.eos.matter.Matter, T > 0.

Why (objection on the 1-7 % trapped-matter method discrepancy): the original `Matter.jacobian` differentiates
the TOTAL state by 4th-order central differences with Y-steps h_Y = rel*max(Y_e, 2e-3).  In trapped matter the
neutrino fraction Y_nu = Y_L - Y_e can be ~0 (Y_L = 0.1, T = 10 MeV: Y_e ~ Y_L), where mu_nu(n_nu, T) varies on the
scale n_nu ~ T^3/(6 hbar^3c^3) ~ 2e-5 fm^-3, i.e. much finer than h_Y*n ~ 1e-4 fm^-3: truncation error of the
finite-difference stencil (not a physics problem) produced the 1-7 % spread.  Here:
  * leptons (e, mu: relativistic FD gas with antiparticles; nu_e: massless) and photons are differentiated
    EXACTLY: at fixed (n_j, T), with chi = dn/dmu|_T, a = dn/dT|_mu = ds/dmu|_T, c = ds/dT|_mu,
        dmu/dn = 1/chi, dmu/dT = -a/chi, ds/dn = a/chi, ds/dT = c - a^2/chi, dP/dn = n/chi, dP/dT = s - n a/chi;
  * nucleons are differentiated by 4th-order central differences in their OWN variables (n_n, n_p, T) with
    relative steps (rel*n_n, rel*n_p, rel*T); nucleon fractions are never small in the regimes used;
  * the chain rule n_j = n (c0_j + sum_i c_ji Y_i) maps to (n, T, Y).
Entropy: s is the TOTAL entropy density (nucleons + e [+ mu] [+ nu_e + nubar_e] + photons), so the isentropic
moduli M_U, M_R hold the total s/n fixed, including the trapped neutrino gas.
"""
from __future__ import annotations
import numpy as np
from .fermi import rfg_mu_from_n, rfg_derivs, massless_mu_from_n, massless_derivs
from .constants import ME, MMU, HBARC, PI2


def _species(matter):
    """List of (name, c0, c[k], kind, mass) with n_j = n (c0 + c . Y) and dmu coefficient vectors."""
    reg, k = matter.regime, matter.k
    if reg == "npe":
        sp = [("n", 1.0, [-1.0]), ("p", 0.0, [1.0]), ("e", 0.0, [1.0])]
        D = np.array([[1.0, -1.0, -1.0]])
    elif reg == "npemu":
        sp = [("n", 1.0, [-1.0, -1.0]), ("p", 0.0, [1.0, 1.0]), ("e", 0.0, [1.0, 0.0]), ("mu", 0.0, [0.0, 1.0])]
        D = np.array([[1.0, -1.0, -1.0, 0.0], [1.0, -1.0, 0.0, -1.0]])
    elif reg == "trapped":
        sp = [("n", 1.0, [-1.0]), ("p", 0.0, [1.0]), ("e", 0.0, [1.0]), ("nu", matter.YL, [-1.0])]
        D = np.array([[1.0, -1.0, -1.0, 1.0]])
    else:   # trapped_mu
        sp = [("n", 1.0, [-1.0, -1.0]), ("p", 0.0, [1.0, 1.0]), ("e", 0.0, [1.0, 0.0]), ("mu", 0.0, [0.0, 1.0]),
              ("nu", matter.YL, [-1.0, 0.0]), ("nu", matter.YLmu, [0.0, -1.0])]
        D = np.array([[1.0, -1.0, -1.0, 0.0, 1.0, 0.0], [1.0, -1.0, 0.0, -1.0, 0.0, 1.0]])
    return sp, D


def jacobian_semi(matter, n, T, Y, rel=2e-3):
    """Batched: n, T (N,), Y (N, k). Returns J (N, 2+k, 2+k); rows (P, sbar, dmu_i), cols (n, T, Y_i)."""
    n = np.atleast_1d(np.asarray(n, float)); N = len(n)
    T = np.broadcast_to(np.asarray(T, float), n.shape).astype(float)
    Y = np.asarray(Y, float).reshape(N, matter.k)
    assert np.all(T > 0)
    k = matter.k
    sp, D = _species(matter)
    nsp = len(sp)
    c0 = np.array([s[1] for s in sp]); C = np.array([s[2] for s in sp])         # (nsp,), (nsp, k)
    nj = n[:, None] * (c0[None, :] + Y @ C.T)                                    # (N, nsp)
    # derivative blocks per species: dmu_j/dn_j', dmu_j/dT, dP/dn_j', dP/dT, ds/dn_j', ds/dT
    dmu_dn = np.zeros((N, nsp, nsp)); dmu_dT = np.zeros((N, nsp))
    dP_dn = np.zeros((N, nsp)); dP_dT = np.zeros(N); ds_dn = np.zeros((N, nsp)); ds_dT = np.zeros(N)
    s_tot = np.zeros(N)
    # --- nucleons by FD in (n_n, n_p, T)
    nn, npp = nj[:, 0], nj[:, 1]
    x0 = np.stack([nn, npp, T], -1)
    h = np.stack([rel * nn, rel * npp, rel * T], -1)
    pts = np.repeat(x0[:, None, :], 12, axis=1)
    cs = (-2, -1, 1, 2)
    for j in range(3):
        for ic, c in enumerate(cs):
            pts[:, 4 * j + ic, j] += c * h[:, j]
    st = matter.nuc.nucleons(pts[..., 0], pts[..., 1], pts[..., 2])
    F = np.stack([st["mu_n"], st["mu_p"], st["P"], st["s"]], -1)                 # (N, 12, 4)
    dF = np.zeros((N, 3, 4))
    for j in range(3):
        f = F[:, 4 * j:4 * j + 4, :]
        dF[:, j, :] = (f[:, 0] - 8 * f[:, 1] + 8 * f[:, 2] - f[:, 3]) / (12 * h[:, j:j + 1])
    st0 = matter.nuc.nucleons(nn, npp, T)
    s_tot += st0["s"]
    for a_, idx in ((0, 0), (1, 1)):                  # mu_n, mu_p
        dmu_dn[:, idx, 0] = dF[:, 0, a_]; dmu_dn[:, idx, 1] = dF[:, 1, a_]; dmu_dT[:, idx] = dF[:, 2, a_]
    dP_dn[:, 0] = dF[:, 0, 2]; dP_dn[:, 1] = dF[:, 1, 2]; dP_dT += dF[:, 2, 2]
    ds_dn[:, 0] = dF[:, 0, 3]; ds_dn[:, 1] = dF[:, 1, 3]; ds_dT += dF[:, 2, 3]
    # --- leptons, exact
    for j in range(2, nsp):
        name = sp[j][0]
        if name in ("e", "mu"):
            m = ME if name == "e" else MMU
            mu = rfg_mu_from_n(nj[:, j], m, T)
            d = rfg_derivs(mu, m, T)
        else:
            mu = massless_mu_from_n(nj[:, j], T)
            d = massless_derivs(mu, T)
        chi, a, c = d["chi"], d["a"], d["c"]
        dmu_dn[:, j, j] = 1 / chi; dmu_dT[:, j] = -a / chi
        dP_dn[:, j] = nj[:, j] / chi; dP_dT += d["s"] - nj[:, j] * a / chi
        ds_dn[:, j] = a / chi; ds_dT += c - a * a / chi
        s_tot += d["s"]
    # --- photons
    if matter.with_photons:
        sg = 4 * PI2 * T ** 3 / 45 / HBARC ** 3
        dP_dT += sg; ds_dT += 3 * sg / T; s_tot += sg
    # --- chain rule to (n, T, Y)
    dnj_dn = nj / n[:, None]                                    # (N, nsp)
    dnj_dY = n[:, None, None] * C[None, :, :]                   # (N, nsp, k)
    J = np.zeros((N, 2 + k, 2 + k))
    J[:, 0, 0] = np.sum(dP_dn * dnj_dn, -1)
    J[:, 0, 1] = dP_dT
    J[:, 0, 2:] = np.einsum("Nj,Njk->Nk", dP_dn, dnj_dY)
    dsn = np.sum(ds_dn * dnj_dn, -1)
    J[:, 1, 0] = dsn / n - s_tot / n ** 2
    J[:, 1, 1] = ds_dT / n
    J[:, 1, 2:] = np.einsum("Nj,Njk->Nk", ds_dn, dnj_dY) / n[:, None]
    dmu_n = np.einsum("Njl,Nl->Nj", dmu_dn, dnj_dn)              # (N, nsp)
    dmu_Y = np.einsum("Njl,Nlk->Njk", dmu_dn, dnj_dY)            # (N, nsp, k)
    J[:, 2:, 0] = dmu_n @ D.T
    J[:, 2:, 1] = dmu_dT @ D.T
    J[:, 2:, 2:] = np.einsum("ij,Njk->Nik", D, dmu_Y)
    return J
