"""Crust prescription (same for every core EoS).

Piecewise polytrope fit of the SLy crust, Read, Lackey, Owen & Friedman, PRD 79, 124032 (2009),
arXiv:0812.2163, Table II (read from the arXiv PDF 2026-11-23):
    P/c^2 = K_i rho^Gamma_i  (rho: rest-mass density in g cm^-3; Read et al. state that in cgs one
    replaces p and K by p/c^2 and K/c^2, i.e. the tabulated K_i give P/c^2 in g cm^-3; checked:
    P(neutron drip) ~ 2.5e30 dyn cm^-2)
    K_i = 6.80110e-9, 1.06186e-6, 5.32697e1, 3.99874e-8 ; Gamma_i = 1.58425, 1.28733, 0.62223, 1.35692
    dividing densities 2.44034e7, 3.78358e11, 2.62780e12 g cm^-3
    eps/c^2 = (1 + a_i) rho + K_i rho^Gamma_i/(Gamma_i - 1),  a_i fixed by continuity, a_0 = 0.
Rest-mass density <-> baryon density: rho = n * m_u, m_u = 931.494 MeV (atomic mass unit).

ASSUMPTIONS (explicit):
  * The crust is glued to the core where P_core(n) = P_crust(n) for 0.03 <= n <= 0.10 fm^-3 (for SLy4 this
    gives n ~ 0.07 fm^-3, close to the SLy core-crust transition 0.076 fm^-3); P and n continuous, small
    eps jump (`glue_eps_jump`, |jump| ~ 0.1 MeV fm^-3, i.e. ~1-2 MeV per baryon, from the different
    rest-mass conventions m_u vs m_N and nuclear binding). Fallback: n_t = 0.08 fm^-3.
  * Delta M = 0 in the crust: M_U = M_R = n dP/dn = Gamma_i P. Weak relaxation in the crust is ignored.
    This is NOT a claim that crustal matter has no bulk viscosity; it only means the crust contributes
    nothing to the relaxation-strength integrals (its volume-weighted compressional energy is tiny).
"""
from __future__ import annotations
import numpy as np
from .constants import MEV_FM3_TO_G_CM3

K = np.array([6.80110e-9, 1.06186e-6, 5.32697e1, 3.99874e-8])
GAM = np.array([1.58425, 1.28733, 0.62223, 1.35692])
RHO_DIV = np.array([2.44034e7, 3.78358e11, 2.62780e12])
M_U_MEV = 931.494
N_T = 0.08


def _a_coeffs():
    a = np.zeros(4)
    for i in range(1, 4):
        r = RHO_DIV[i - 1]
        e_lo = (1 + a[i - 1]) * r + K[i - 1] * r ** GAM[i - 1] / (GAM[i - 1] - 1)
        a[i] = e_lo / r - 1 - K[i] * r ** GAM[i] / (GAM[i] - 1) / r
    return a


A = _a_coeffs()


def crust_of_rho(rho):
    """rho [g cm^-3] -> dict n [fm^-3], P, eps, M [MeV fm^-3]."""
    rho = np.atleast_1d(np.asarray(rho, float))
    i = np.searchsorted(RHO_DIV, rho)
    P_g = K[i] * rho ** GAM[i]                       # P/c^2 in g cm^-3
    eps_g = (1 + A[i]) * rho + P_g / (GAM[i] - 1)
    P = P_g / MEV_FM3_TO_G_CM3
    eps = eps_g / MEV_FM3_TO_G_CM3
    n = rho / MEV_FM3_TO_G_CM3 / M_U_MEV
    return dict(n=n, P=P, eps=eps, M=GAM[i] * P, Gamma=GAM[i])


def glue(core, P_surf=1e-12, npts=80, n_lo=0.03, n_hi=0.10):
    """Prepend the crust to a core table dict (arrays n, P, eps, M_U, M_R sorted in n).
    Glue point: the (last) crossing of P_core(n) and P_crust(n) for n in [n_lo, n_hi] fm^-3 (P and n
    continuous; eps has a small jump, reported as glue_eps_jump in MeV fm^-3). Fallback if no crossing:
    n_t = N_T. Core points below the glue point are dropped.
    Returns a new dict with key 'region' (0 crust, 1 core) and scalars glue_n, glue_eps_jump."""
    ncore = np.asarray(core["n"]); Pc = np.asarray(core["P"]); ec = np.asarray(core["eps"])
    to_rho = MEV_FM3_TO_G_CM3 * M_U_MEV
    sel = np.where((ncore >= n_lo) & (ncore <= n_hi))[0]
    d = Pc[sel] - crust_of_rho(ncore[sel] * to_rho)["P"]
    cross = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if len(cross):
        j = cross[-1]; i0, i1 = sel[j], sel[j + 1]
        w = d[j] / (d[j] - d[j + 1])
        n_glue = float(ncore[i0] + w * (ncore[i1] - ncore[i0]))
    else:
        n_glue = float(N_T)
    keep = ncore > n_glue
    rho_top = n_glue * to_rho
    e_core_glue = float(np.interp(n_glue, ncore, ec))
    jump = e_core_glue - float(crust_of_rho(rho_top)["eps"][0])
    rho_bot = (P_surf * MEV_FM3_TO_G_CM3 / K[0]) ** (1 / GAM[0])
    rho = np.geomspace(rho_bot, rho_top, npts)[:-1]
    c = crust_of_rho(rho)
    nc = len(rho); nk = int(keep.sum())
    out = {}
    for key, v in core.items():
        v = np.asarray(v)
        if v.ndim == 0 or len(v) != len(ncore):
            out[key] = v; continue
        v = v[keep]
        if key in ("n", "P", "eps"):
            out[key] = np.concatenate([c[key], v])
        elif key in ("M_U", "M_R", "M_U_T", "M_R_T"):
            out[key] = np.concatenate([c["M"], v])
        elif key in ("dM", "dM_AB", "dM_ch0", "dM_ch1", "dM_T"):
            out[key] = np.concatenate([np.zeros(nc), v])
        elif key == "Qmin":
            out[key] = np.concatenate([np.full(nc, np.inf), v])
        else:
            out[key] = np.concatenate([np.full(nc, np.nan), v.astype(float)])
    out["region"] = np.concatenate([np.zeros(nc, int), np.ones(nk, int)])
    out["glue_n"] = n_glue
    out["glue_eps_jump"] = jump
    return out
