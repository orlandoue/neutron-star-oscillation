"""Nonrelativistic Skyrme nucleons (SLy4) at zero and finite temperature.

Energy density (MeV fm^-3, rest mass mN*n added):
  H = sum_q K_q tau_q + H_pot(n_n, n_p) [+ dL shift],   K_q = hbar^2/2m*_q = h2m + C1 n + C2 n_q
  C1 = [t1(2+x1) + t2(2+x2)]/8,  C2 = [t2(2x2+1) - t1(2x1+1)]/8
  H_pot = t0/2 [(1+x0/2) n^2 - (x0+1/2)(nn^2+np^2)] + t3/12 n^a [(1+x3/2) n^2 - (x3+1/2)(nn^2+np^2)]
  shift (seed convention, J fixed, L -> L + dL):  dL (nn-np)^2/n * (n-N0_SHIFT)/(3 N0_SHIFT), N0_SHIFT = 0.16
Finite T (standard Skyrme quasiparticles; K_q depends only on densities):
  n_q = (T/K_q)^{3/2} F_{1/2}(eta_q) / (2 pi^2),  tau_q = (T/K_q)^{5/2} F_{3/2}(eta_q)/(2 pi^2)
  s_q = (T/K_q)^{3/2} S(eta_q)/(2 pi^2),  mu_q = mN + T eta_q + U_q,  U_q = dH/dn_q |_tau
  f = H + mN n - T s,  P = sum mu_q n_q - f.
Parameters: SLy4 [Chabanat et al., Nucl. Phys. A 635, 231 (1998)].
  [NO VERIFICADO contra la publicación original (no está en arXiv)]; validated numerically against the
  SLy4 nuclear-matter properties tabulated by Dutra et al., PRC 85, 035201 (2012), arXiv:1202.3902
  (n0 = 0.160, E/A = -15.97, K = 229.9, J = 32.0, L = 45.9, Ksym = -119.7 MeV) -> see tests.
Masses: hbar^2/2m = 20.73553 MeV fm^2, mN = 939.0 MeV for both nucleons (seed convention).
"""
from __future__ import annotations
import numpy as np
from .fermi import fermi_nr, eta_from_F12
from .constants import PI2

SLY4 = dict(t0=-2488.91, t1=486.82, t2=-546.39, t3=13777.0, x0=0.834, x1=-0.344, x2=-1.0, x3=1.354,
            alpha=1 / 6, h2m=20.73553, mN=939.0)
N0_SHIFT = 0.16


class Skyrme:
    relativistic = False

    def __init__(self, params=SLY4, dL=0.0, name=None):
        self.p = dict(params)
        self.dL = float(dL)
        self.name = name or (f"SLy4(dL={dL:+.0f})" if dL else "SLy4")
        p = self.p
        self.C1 = (p["t1"] * (2 + p["x1"]) + p["t2"] * (2 + p["x2"])) / 8
        self.C2 = (p["t2"] * (2 * p["x2"] + 1) - p["t1"] * (2 * p["x1"] + 1)) / 8
        self.mn = self.mp = p["mN"]

    # ---- potential part and its derivatives ----
    def _Hpot(self, nn, np_):
        p = self.p; n = nn + np_; a = p["alpha"]
        q2 = nn ** 2 + np_ ** 2
        H = p["t0"] / 2 * ((1 + p["x0"] / 2) * n ** 2 - (p["x0"] + 0.5) * q2)
        H += p["t3"] / 12 * n ** a * ((1 + p["x3"] / 2) * n ** 2 - (p["x3"] + 0.5) * q2)
        dH_dn = []
        for nq in (nn, np_):
            d = p["t0"] / 2 * ((1 + p["x0"] / 2) * 2 * n - (p["x0"] + 0.5) * 2 * nq)
            d += p["t3"] / 12 * (a * n ** (a - 1) * ((1 + p["x3"] / 2) * n ** 2 - (p["x3"] + 0.5) * q2)
                                 + n ** a * ((1 + p["x3"] / 2) * 2 * n - (p["x3"] + 0.5) * 2 * nq))
            dH_dn.append(d)
        if self.dL != 0.0:
            c = self.dL / (3 * N0_SHIFT); dlt = nn - np_
            H = H + c * dlt ** 2 * (1 - N0_SHIFT / n)
            g2 = c * dlt ** 2 * N0_SHIFT / n ** 2
            dH_dn[0] = dH_dn[0] + c * 2 * dlt * (1 - N0_SHIFT / n) + g2
            dH_dn[1] = dH_dn[1] - c * 2 * dlt * (1 - N0_SHIFT / n) + g2
        return H, dH_dn[0], dH_dn[1]

    def nucleons(self, nn, np_, T):
        """Nucleon thermodynamics. Returns dict P, eps, s (densities), mu_n, mu_p (MeV, with rest mass),
        plus effective quantities. Arrays broadcast."""
        nn, np_, T = np.broadcast_arrays(np.asarray(nn, float), np.asarray(np_, float), np.asarray(T, float))
        n = nn + np_
        Kq = [self.p["h2m"] + self.C1 * n + self.C2 * nq for nq in (nn, np_)]
        taus, sq, kin_mu = [], [], []
        T0 = np.all(T == 0)
        for nq, K in zip((nn, np_), Kq):
            if T0:
                kf2 = (3 * PI2 * np.maximum(nq, 0)) ** (2 / 3)
                taus.append(0.6 * kf2 * nq)
                sq.append(np.zeros_like(nq))
                kin_mu.append(K * kf2)
            else:
                lam = T / K                                    # fm^-2
                F = 2 * PI2 * nq / lam ** 1.5
                eta = eta_from_F12(F)
                _, F32, Sig, _ = fermi_nr(eta)
                taus.append(lam ** 2.5 * F32 / (2 * PI2))
                sq.append(lam ** 1.5 * Sig / (2 * PI2))
                kin_mu.append(T * eta)
        Hp, dHn, dHp = self._Hpot(nn, np_)
        H = Kq[0] * taus[0] + Kq[1] * taus[1] + Hp
        tau = taus[0] + taus[1]
        Un = self.C1 * tau + self.C2 * taus[0] + dHn
        Up = self.C1 * tau + self.C2 * taus[1] + dHp
        mN = self.p["mN"]
        mu_n = mN + kin_mu[0] + Un
        mu_p = mN + kin_mu[1] + Up
        s = sq[0] + sq[1]
        eps = H + mN * n
        P = mu_n * nn + mu_p * np_ - (eps - T * s)
        return dict(P=P, eps=eps, s=s, mu_n=mu_n, mu_p=mu_p, mstar_n=self.p["h2m"] / Kq[0],
                    mstar_p=self.p["h2m"] / Kq[1])

    def energy_per_baryon_T0(self, n, xp):
        """E/A - mN at T=0 (MeV)."""
        r = self.nucleons(n * (1 - xp), n * xp, 0.0)
        return r["eps"] / n - self.p["mN"]
