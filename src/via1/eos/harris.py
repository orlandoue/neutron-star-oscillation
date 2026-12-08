"""Cross-validation against Harris, arXiv:2505.12133 (INSPIRE 2922429), "(On the) symmetry energy expansion
and the peak value of the bulk viscosity" (PRC, 2025).

(1) `Parabolic`: nucleon model E/A = m + B(n) + S(n) delta^2 with Harris Eqs. (5)-(7):
      B(n) = -Bsat + K/18 u^2 + Q/162 u^3,  S(n) = J + L/3 u + Ksym/18 u^2 + Qsym/162 u^3, u = (n-n0)/n0
    (T = 0 only). Feeding it to via1.eos.matter.Matter('npe') gives the exact numerical Delta M for this
    functional, which must agree with Harris' closed forms to leading order in x_p.
(2) Closed forms:  Eq. (22)  zeta_max(n0) = 2 n0 x (1 - 8x + 36x^2) (L-J)^2 / (3 omega J)
                   <=>  Delta M(n0) = 2 omega zeta_max = 4 n0 x (1-8x+36x^2)(L-J)^2 / (3J)
               Eq. (12)  64 S^3 (1-2x)^3 = 3 pi^2 n x (hbar c)^3   (massless electrons)
               Eq. (28)  tau_min(n0) = J (K+Ksym+6L) / (6 omega (L-J)^2 x) [1 + 4 (3J+6L+Ksym+2K) x/(K+Ksym+6L)]
    and the general identity tau_min = 2 M / (omega Delta M) (energy 1/2 M (dn/n)^2, rate zeta omega^2 ...),
    so omega tau_min ~ local Q_min.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from .constants import HBARC, PI2


class Parabolic:
    relativistic = False

    def __init__(self, n0=0.16, Bsat=16.0, K=230.0, Q=0.0, J=32.0, L=60.0, Ksym=0.0, Qsym=0.0, m=939.0,
                 name=None):
        self.n0, self.Bsat, self.K, self.Q, self.J, self.L, self.Ksym, self.Qsym = n0, Bsat, K, Q, J, L, Ksym, Qsym
        self.m = self.mn = self.mp = m
        self.name = name or f"Parabolic(J={J},L={L})"

    def _B(self, n):
        u = (n - self.n0) / self.n0
        return (-self.Bsat + self.K / 18 * u ** 2 + self.Q / 162 * u ** 3,
                (self.K / 9 * u + self.Q / 54 * u ** 2) / self.n0)

    def S(self, n):
        u = (n - self.n0) / self.n0
        return (self.J + self.L / 3 * u + self.Ksym / 18 * u ** 2 + self.Qsym / 162 * u ** 3,
                (self.L / 3 + self.Ksym / 9 * u + self.Qsym / 54 * u ** 2) / self.n0)

    def nucleons(self, nn, np_, T):
        nn, np_ = np.broadcast_arrays(np.asarray(nn, float), np.asarray(np_, float))
        if not np.all(np.asarray(T) == 0):
            raise NotImplementedError("Parabolic model is T = 0 only")
        n = nn + np_; d = (nn - np_) / n
        B, Bp = self._B(n); S, Sp = self.S(n)
        e = self.m + B + S * d ** 2
        de_dn = Bp + Sp * d ** 2
        mu_n = e + n * de_dn + 2 * S * d * (1 - d)
        mu_p = e + n * de_dn - 2 * S * d * (1 + d)
        P = n ** 2 * de_dn
        return dict(P=P, eps=n * e, s=np.zeros_like(n), mu_n=mu_n, mu_p=mu_p)


def x_eq_harris(S, n):
    """Eq. (12) with massless electrons."""
    f = lambda x: 64 * S ** 3 * (1 - 2 * x) ** 3 - 3 * PI2 * n * x * HBARC ** 3
    return brentq(f, 1e-8, 0.5)


def dM_n0_harris(J, L, n0=0.16):
    x = x_eq_harris(J, n0)
    return 4 * n0 * x * (1 - 8 * x + 36 * x ** 2) * (L - J) ** 2 / (3 * J), x


def tau_min_n0_harris(J, L, K, Ksym, omega, n0=0.16):
    x = x_eq_harris(J, n0)
    return J * (K + Ksym + 6 * L) / (6 * omega * (L - J) ** 2 * x) * (1 + 4 * (3 * J + 6 * L + Ksym + 2 * K) * x
                                                                      / (K + Ksym + 6 * L))
