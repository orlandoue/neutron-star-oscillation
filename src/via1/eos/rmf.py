"""Relativistic mean-field nucleons at zero and finite temperature.

(1) NLRMF: sigma-omega-rho with nonlinear couplings in the FSU/IUFSU convention
    [Fattoyev, Horowitz, Piekarewicz & Shen, PRC 82, 055803 (2010), arXiv:1008.3030, Eq. (1)]:
      L_int = psibar[g_s phi - (g_v V + g_rho/2 tau.b)gamma]psi - kappa/3!(g_s phi)^3 - lambda/4!(g_s phi)^4
              + zeta/4!(g_v^2 V.V)^2 + Lambda_v (g_rho^2 b.b)(g_v^2 V.V)
    Mean fields Phi = g_s phi, W = g_v V0, R = g_rho b0 (MeV); m* = M - Phi;
      mu_n = nu_n + W - R/2,  mu_p = nu_p + W + R/2   (nu_q: effective chemical potentials)
      P = sum_q P_kin(nu_q, m*, T) - (m_s/g_s)^2 Phi^2/2 - kappa Phi^3/6 - lambda Phi^4/24
          + (m_v/g_v)^2 W^2/2 + zeta W^4/24 + (m_rho/g_rho)^2 R^2/2 + Lambda_v W^2 R^2    [/(hbar c)^3]
    Field equations = stationarity of P at fixed mu:
      (m_s/g_s)^2 Phi + kappa Phi^2/2 + lambda Phi^3/6 = n_s (hbar c)^3
      (m_v/g_v)^2 W + zeta W^3/6 + 2 Lambda_v W R^2 = n (hbar c)^3
      (m_rho/g_rho)^2 R + 2 Lambda_v W^2 R = (n_p - n_n)/2 (hbar c)^3
    Parameter sets (Table I of arXiv:1008.3030 for NL3, FSU, IU-FSU; Table I of arXiv:1408.4159 for FSU2),
    read from the arXiv PDFs on 2026-11-23:
      columns m_s, m_v, m_rho [MeV], g_s^2, g_v^2, g_rho^2, kappa [MeV], lambda, zeta, Lambda_v ; M = 939 MeV.
(2) DDRMF: density-dependent couplings, DD2 [Typel et al., PRC 81, 015803 (2010), arXiv:0908.2344,
    Tables II-III, Eqs. (75)-(77)]:  Gamma_i(n) = Gamma_i(n_sat) f_i(n/n_sat),
      f(x) = a (1+b(x+d)^2)/(1+c(x+d)^2) (sigma, omega),  f_rho = exp[-a(x-1)];
    rho couples with tau_3 (Pauli matrix, +-1): this convention reproduces J ~ 31.7 MeV (curvature),
    see tests. Rearrangement self-energy Sigma_R enters mu_q and P = ... + n Sigma_R.
"""
from __future__ import annotations
import numpy as np
from .fermi import rfg, rfg_mu_from_n
from .constants import HBARC, PI2

H3 = HBARC ** 3

# m_s, m_v, m_rho, gs2, gv2, grho2, kappa, lambda, zeta, Lambda_v
NL_SETS = {
    "NL3":   (508.194, 782.501, 763.000, 104.3871, 165.5854, 79.6000, 3.8599, -0.015905, 0.00, 0.000),
    "FSU":   (491.500, 782.500, 763.000, 112.1996, 204.5469, 138.4701, 1.4203, +0.023762, 0.06, 0.030),
    "IUFSU": (491.500, 782.500, 763.000, 99.4266, 169.8349, 184.6877, 3.3808, +0.000296, 0.03, 0.046),
    "FSU2":  (497.479, 782.500, 763.000, 108.0943, 183.7893, 80.4656, 3.0029, -0.000533, 0.0256, 0.000823),
}
# published bulk properties for validation: n0, E/A, K, J, L  (same tables, Table II/IV)
NL_PUBLISHED = {
    "NL3": dict(n0=0.148, EA=-16.24, K=271.5, J=37.29, L=118.2, Mmax=2.78),
    "FSU": dict(n0=0.148, EA=-16.30, K=230.0, J=32.59, L=60.5, Mmax=1.72),
    "IUFSU": dict(n0=0.155, EA=-16.40, K=231.2, J=31.30, L=47.2, Mmax=1.94),
    "FSU2": dict(n0=0.1505, EA=-16.28, K=238.0, J=37.62, L=112.8, Mmax=2.07),
}
DD2 = dict(mn=939.56536, mp=938.27203, m_w=783.0, m_s=546.212459, m_r=763.0, nsat=0.149065,
           G_w=(13.342362, 1.369718, 0.496475, 0.817753, 0.638452),
           G_s=(10.686681, 1.357630, 0.634442, 1.005358, 0.575810),
           G_r=(3.626940, 0.518903))
DD2_PUBLISHED = dict(n0=0.149065, EA=-16.02, K=242.7, J_paper=32.73, L_paper=57.94, Mmax=2.42)


def _solve_scalar(phi0, resid, tol=1e-13, maxit=80):
    """Vectorised secant/bisection-safeguarded solve of resid(phi)=0 with phi in (0, ~M)."""
    x0 = np.array(phi0, float)
    x1 = x0 * (1 + 1e-4) + 1e-6
    f0 = resid(x0); f1 = resid(x1)
    for _ in range(maxit):
        d = f1 - f0
        x2 = np.where(np.abs(d) > 0, x1 - f1 * (x1 - x0) / np.where(np.abs(d) > 0, d, 1.0), x1)
        x2 = np.clip(x2, 1e-8, 935.0)
        if np.all(np.abs(x2 - x1) <= tol * (1 + np.abs(x2))):
            return x2
        x0, f0 = x1, f1
        x1 = x2; f1 = resid(x1)
    return x1


class _RMFBase:
    relativistic = True

    def _kin(self, nn, np_, T, mstar_n, mstar_p, nu_guess=(None, None)):
        out = []
        for nq, ms, g in zip((nn, np_), (mstar_n, mstar_p), nu_guess):
            nu = rfg_mu_from_n(nq, ms, T, 2.0, mu0=g)
            r = rfg(nu, ms, T, 2.0)
            r["nu"] = nu
            out.append(r)
        return out


class NLRMF(_RMFBase):
    def __init__(self, set_name="IUFSU", params=None, M=939.0, name=None):
        par = params if params is not None else NL_SETS[set_name]
        (self.ms, self.mv, self.mr, self.gs2, self.gv2, self.gr2, self.kappa, self.lam, self.zeta,
         self.Lv) = par
        self.M = M; self.mn = self.mp = M
        self.name = name or set_name
        self.Cs = self.ms ** 2 / self.gs2; self.Cv = self.mv ** 2 / self.gv2; self.Cr = self.mr ** 2 / self.gr2

    def with_Lambda(self, Lv, gr2, name=None):
        p = (self.ms, self.mv, self.mr, self.gs2, self.gv2, gr2, self.kappa, self.lam, self.zeta, Lv)
        return NLRMF(params=p, M=self.M, name=name or f"{self.name}[Lv={Lv:.4f}]")

    def vector_fields(self, nn, np_):
        """omega/rho mean fields. R = d/(Cr + 2 Lv W^2) is substituted into the omega equation,
        F(W) = Cv W + zeta W^3/6 + 2 Lv W R(W)^2 - n = 0, which has a unique root in [0, n/Cv] for
        zeta, Lv >= 0 (all extra terms positive); safeguarded Newton-bisection."""
        n = (nn + np_) * H3; d = 0.5 * (np_ - nn) * H3
        lo = np.zeros_like(n); hi = n / self.Cv
        W = 0.5 * (lo + hi)
        for _ in range(200):
            den = self.Cr + 2 * self.Lv * W ** 2
            R = d / den
            F = self.Cv * W + self.zeta / 6 * W ** 3 + 2 * self.Lv * W * R ** 2 - n
            dR = -d * 4 * self.Lv * W / den ** 2
            dF = self.Cv + self.zeta / 2 * W ** 2 + 2 * self.Lv * R ** 2 + 4 * self.Lv * W * R * dR
            lo = np.where(F < 0, W, lo); hi = np.where(F > 0, W, hi)
            Wn = W - F / dF
            Wn = np.where((Wn <= lo) | (Wn >= hi), 0.5 * (lo + hi), Wn)
            if np.all(np.abs(Wn - W) <= 1e-14 * (1 + np.abs(W))):
                W = Wn; break
            W = Wn
        R = d / (self.Cr + 2 * self.Lv * W ** 2)
        return W, R

    def nucleons(self, nn, np_, T):
        nn, np_, T = np.broadcast_arrays(np.asarray(nn, float), np.asarray(np_, float), np.asarray(T, float))
        W, R = self.vector_fields(nn, np_)
        cache = {}

        def resid(phi):
            ms_ = self.M - phi
            k = self._kin(nn, np_, T, ms_, ms_, cache.get("nu", (None, None)))
            if not np.all(T == 0):
                cache["nu"] = (k[0]["nu"], k[1]["nu"])
            cache["k"] = k
            ns = k[0]["ns"] + k[1]["ns"]
            return self.Cs * phi + self.kappa / 2 * phi ** 2 + self.lam / 6 * phi ** 3 - ns * H3

        phi0 = np.clip(0.4 * self.M * (nn + np_) / 0.15 / (1 + (nn + np_) / 0.15), 1.0, 800.0)
        phi = _solve_scalar(phi0, resid)
        resid(phi)
        k = cache["k"]
        Pm = (-self.Cs * phi ** 2 / 2 - self.kappa * phi ** 3 / 6 - self.lam * phi ** 4 / 24
              + self.Cv * W ** 2 / 2 + self.zeta * W ** 4 / 24 + self.Cr * R ** 2 / 2
              + self.Lv * W ** 2 * R ** 2) / H3
        P = k[0]["P"] + k[1]["P"] + Pm
        mu_n = k[0]["nu"] + W - R / 2; mu_p = k[1]["nu"] + W + R / 2
        s = k[0]["s"] + k[1]["s"]
        eps = -P + mu_n * nn + mu_p * np_ + T * s
        return dict(P=P, eps=eps, s=s, mu_n=mu_n, mu_p=mu_p, mstar=self.M - phi, W=W, R=R, Phi=phi)


class DDRMF(_RMFBase):
    def __init__(self, par=DD2, name="DD2"):
        self.p = par; self.name = name
        self.mn, self.mp = par["mn"], par["mp"]

    def couplings(self, n):
        p = self.p; x = n / p["nsat"]
        out = {}
        for key in ("G_s", "G_w"):
            G0, a, b, c, d = p[key]
            f = a * (1 + b * (x + d) ** 2) / (1 + c * (x + d) ** 2)
            fp = a * (2 * b * (x + d) * (1 + c * (x + d) ** 2) - (1 + b * (x + d) ** 2) * 2 * c * (x + d)) / (
                1 + c * (x + d) ** 2) ** 2
            out[key] = (G0 * f, G0 * fp / p["nsat"])           # Gamma, dGamma/dn [fm^3]
        G0, a = p["G_r"]
        f = np.exp(-a * (x - 1))
        out["G_r"] = (G0 * f, -a * G0 * f / p["nsat"])
        return out

    def nucleons(self, nn, np_, T):
        nn, np_, T = np.broadcast_arrays(np.asarray(nn, float), np.asarray(np_, float), np.asarray(T, float))
        p = self.p; n = nn + np_; n3 = np_ - nn
        cp = self.couplings(n)
        Gs, dGs = cp["G_s"]; Gw, dGw = cp["G_w"]; Gr, dGr = cp["G_r"]
        # fields in MeV: Phi = Gs^2/ms^2 ns, W = Gw^2/mw^2 n, R = Gr^2/mr^2 n3  (natural units)
        W = Gw ** 2 / p["m_w"] ** 2 * n * H3
        R = Gr ** 2 / p["m_r"] ** 2 * n3 * H3
        cache = {}

        def resid(phi):
            k = self._kin(nn, np_, T, self.mn - phi, self.mp - phi, cache.get("nu", (None, None)))
            if not np.all(T == 0):
                cache["nu"] = (k[0]["nu"], k[1]["nu"])
            cache["k"] = k
            ns = k[0]["ns"] + k[1]["ns"]
            return phi - Gs ** 2 / p["m_s"] ** 2 * ns * H3

        phi = _solve_scalar(np.clip(350.0 * n / (0.15 + n), 1.0, 800.0), resid)
        resid(phi)
        k = cache["k"]; ns = k[0]["ns"] + k[1]["ns"]
        SigR = dGw / Gw * W * n + dGr / Gr * R * n3 - dGs / Gs * phi * ns      # MeV
        P = k[0]["P"] + k[1]["P"] + n * SigR - 0.5 * phi * ns + 0.5 * W * n + 0.5 * R * n3
        mu_n = k[0]["nu"] + W - R + SigR
        mu_p = k[1]["nu"] + W + R + SigR
        s = k[0]["s"] + k[1]["s"]
        eps = -P + mu_n * nn + mu_p * np_ + T * s
        return dict(P=P, eps=eps, s=s, mu_n=mu_n, mu_p=mu_p, mstar=self.mn - phi, W=W, R=R, Phi=phi)


# ---------------------------------------------------------------- L-tunable families
KF_FIX = 1.15                                   # fm^-1 (IUFSU prescription, arXiv:1008.3030 Sec. II)
N_FIX = 2 * KF_FIX ** 3 / (3 * PI2)             # = 0.1027 fm^-3


def family_member(base="FSU2", Lv=0.0):
    """Base NL set with omega-rho coupling Lambda_v changed and g_rho^2 retuned so that the symmetry
    energy at k_F = 1.15 fm^-1 is unchanged (symmetric matter untouched) -> L varies at ~fixed J."""
    from scipy.optimize import brentq
    from .saturation import _S
    b = NLRMF(base)
    S0 = float(_S(b, N_FIX))
    f = lambda g2: float(_S(b.with_Lambda(Lv, g2), N_FIX)) - S0
    g2 = brentq(f, 0.3 * b.gr2, 20 * b.gr2, xtol=1e-12)
    return b.with_Lambda(Lv, g2, name=f"{base}wr(Lv={Lv:.4f})")
