"""Linear bulk response of first-order (BDNK) hydrodynamics to a homogeneous compression.

A fluid element (no gradients, so sigma^{mu nu} = 0, heat flux Q^mu = 0) is compressed with a
prescribed expansion rate theta(t) = -ds/dt, s = delta n / n.  Laplace variable p = i omega.

(1) Kovtun 1907.08191, uncharged fluid, general frame [Eqs. (2.4a,b)]:
      E = eps + eps1 Tdot/T + eps2 theta,   P = p + pi1 Tdot/T + pi2 theta,
    energy conservation  dE/dt + (E + P) theta = 0, and Tdot/T = v_s^2 epsdot / w (uncharged, w = eps + p).
(2) Bemfica-Disconzi-Noronha 2009.11388, Eqs. (10a)-(10e), (12a,b) (with baryon current J = n u):
      A = tau_eps D,  Pi = -zeta theta + tau_P D,  D = u.grad eps + w theta.
All statements are checked symbolically by `checks()`.
"""
from __future__ import annotations

import sympy as sp


def kovtun_uncharged():
    p, w, vs2, e1, e2, p1, p2 = sp.symbols("p w v_s2 epsilon1 epsilon2 pi1 pi2", positive=True)
    shat = sp.Symbol("shat")
    theta = -p * shat
    ehat = sp.Symbol("ehat")
    # linearised energy equation: p*ehat + eps1*v_s^2/w * p^2 ehat + eps2 * p * theta + w theta = 0
    sol = sp.solve(sp.Eq(p * ehat + e1 * vs2 / w * p ** 2 * ehat + e2 * p * theta + w * theta, 0), ehat)[0]
    Phat = vs2 * sol + p1 * vs2 / w * p * sol + p2 * theta
    M = sp.simplify(Phat / shat)
    return M, dict(p=p, w=w, vs2=vs2, e1=e1, e2=e2, p1=p1, p2=p2)


def checks() -> dict:
    out = {}
    M, s = kovtun_uncharged()
    p, w, vs2, e1, e2, p1, p2 = (s[k] for k in ("p", "w", "vs2", "e1", "e2", "p1", "p2"))
    zeta_K = vs2 * (p1 - vs2 * e1) - p2 + vs2 * e2           # Kovtun footnote 8
    tau1 = vs2 * e1 / w
    zinf = p1 * e2 / e1 - p2
    C = (zeta_K - zinf) / tau1
    M0 = vs2 * w
    out["kovtun_M_closed_form"] = str(sp.factor(M))
    out["kovtun_M0_equals_vs2_w"] = sp.simplify(M.subs(p, 0) - M0) == 0
    out["kovtun_dM_dp_at_0_equals_zeta"] = sp.simplify(sp.diff(M, p).subs(p, 0) - zeta_K) == 0
    decomp = M0 + zinf * p + C * p * tau1 / (1 + p * tau1)
    out["kovtun_partial_fractions_exact"] = sp.simplify(M - decomp) == 0
    out["kovtun_tau1"] = str(tau1)
    out["kovtun_zeta_inf"] = str(zinf)
    out["kovtun_C_debye_strength"] = str(sp.simplify(C))
    out["kovtun_zeta_minus_zinf_factorised"] = sp.simplify(
        (zeta_K - zinf) + (p1 - vs2 * e1) * (e2 - vs2 * e1) / e1) == 0
    # BDN frame expressed in Kovtun's coefficients
    te, tP, z = sp.symbols("tau_eps tau_P zeta", positive=True)
    bdn = {e1: te * w / vs2, e2: te * w, p1: tP * w / vs2, p2: tP * w - z}
    out["bdn_in_kovtun_zeta_matches"] = sp.simplify(zeta_K.subs(bdn) - z) == 0
    out["bdn_in_kovtun_tau1_equals_tau_eps"] = sp.simplify(tau1.subs(bdn) - te) == 0
    out["bdn_in_kovtun_M_is_navier_stokes"] = sp.simplify(M.subs(bdn) - (M0 + z * p)) == 0
    # (2) BDN charged, homogeneous: D obeys D + tau_eps Ddot = 0 -> Dhat = 0 at p != -1/tau_eps
    n, Pe, Pn = sp.symbols("n P_eps P_n", positive=True)
    shat = sp.Symbol("shat")
    theta = -p * shat
    Dhat, ehat = sp.symbols("Dhat ehat")
    sD = sp.solve(sp.Eq(Dhat + te * p * Dhat, 0), Dhat)
    out["bdn_charged_D_forced_solution"] = str(sD)          # [0]
    e_sol = sp.solve(sp.Eq(p * ehat + w * theta, 0), ehat)[0]   # D = 0
    dn = n * shat                                           # baryon conservation
    Pi = -z * theta + tP * 0
    Mc = sp.simplify((Pe * e_sol + Pn * dn + Pi) / shat)
    out["bdn_charged_M"] = str(Mc)
    out["bdn_charged_M_is_adiabatic_plus_zeta_p"] = sp.simplify(Mc - (w * Pe + n * Pn + z * p)) == 0
    # (3) matching to a Debye (relaxational) response with zeta = dM tau
    om, tau, dM, MR = sp.symbols("omega tau DeltaM M_R", positive=True)
    MD = MR + dM * sp.I * om * tau / (1 + sp.I * om * tau)
    MNS = MR + sp.I * om * dM * tau
    out["ImNS_over_ImDebye"] = str(sp.simplify(sp.im(MNS) / sp.im(sp.expand_complex(MD))))
    out["ImNS_over_ImDebye_is_1_plus_w2tau2"] = sp.simplify(sp.im(MNS) / sp.im(sp.expand_complex(MD)) - (1 + om ** 2 * tau ** 2)) == 0
    out["NS_Taylor_matches_Debye_to_O_omega"] = sp.simplify(sp.series(MD - MNS, om, 0, 2).removeO()) == 0
    out["NS_below_ceiling_iff"] = "omega*zeta <= DeltaM/2  <=>  omega*tau <= 1/2"
    return out
