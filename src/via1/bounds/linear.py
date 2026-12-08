"""Linear (small-amplitude) responses: Theorem A and its counterexamples.

Convention: time dependence e^{i w t}; complex modulus M(w) = p_hat / s_hat.
Debye class: M(w) = M_R + int dm(tau) i w tau / (1 + i w tau), m >= 0, total mass Delta M.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.integrate import quad


def debye(w, MR, dM, tau):
    w = np.atleast_1d(w)[:, None]
    z = 1j * w * np.asarray(tau)[None, :]
    return MR + np.sum(np.asarray(dM)[None, :] * z / (1 + z), axis=1)


def tan_bound(MR, MU):
    return (MU - MR) / (2.0 * np.sqrt(MR * MU))


def max_over_w(fun, lw_lo=-6, lw_hi=6, n=3000):
    """Maximise fun(w) (vectorised) on a log grid then polish with bounded Brent in log w."""
    lw = np.linspace(lw_lo, lw_hi, n)
    v = fun(10.0 ** lw)
    i = int(np.argmax(v))
    a, b = lw[max(i - 1, 0)], lw[min(i + 1, n - 1)]
    r = minimize_scalar(lambda x: -fun(np.array([10.0 ** x]))[0], bounds=(a, b), method="bounded",
                        options={"xatol": 1e-12})
    return max(-r.fun, v[i]), 10.0 ** r.x


# ---------------- continuous spectra ----------------

def havriliak_negami(w, MR, MU, tau, alpha, gam):
    """M = M_U - Delta M / (1 + (i w tau)^alpha)^gam ; Cole-Cole: gam = 1; Cole-Davidson: alpha = 1."""
    z = (1j * np.asarray(w) * tau) ** alpha
    return MU - (MU - MR) / (1 + z) ** gam


def hn_distribution(lnx, alpha, gam):
    """Relaxation-time density g(ln x), x = tau'/tau, such that
    1/(1+(i w tau)^alpha)^gam = int g(ln x) / (1 + i w tau x) d ln x   (Stieltjes inversion).
    Nonnegative iff 0 < alpha <= 1 and 0 < alpha*gam <= 1."""
    x = np.exp(lnx)
    return np.imag((1 + x ** (-alpha) * np.exp(-1j * np.pi * alpha)) ** (-gam)) / np.pi


def lognormal_M(w, MR, dM, tau0, sigma, n=801):
    """Log-normal distribution of relaxation times (positive measure, Debye class)."""
    lt = np.linspace(-8 * sigma, 8 * sigma, n)
    wts = np.exp(-lt ** 2 / (2 * sigma ** 2)); wts /= wts.sum()
    return debye(w, MR, dM * wts, tau0 * np.exp(lt))


# ---------------- non-Debye passive responses (counterexamples) ----------------

def inertial(w, MR, MU, w0, Gam):
    """Second-order (resonant) passive response with M(0)=M_R, M(inf)=M_U:
    M = M_U - Delta M w0^2/(w0^2 - w^2 + i w Gam).  Im M(w0) = Delta M w0/Gam."""
    w = np.asarray(w, dtype=complex)
    return MU - (MU - MR) * w0 ** 2 / (w0 ** 2 - w ** 2 + 1j * w * Gam)


def coupled_channels(w, MR, G, L, b):
    """Reactive mixture, delta mu = G u, du/dt = -L G u - b ds/dt:
    M(w) = M_R + i w b^T G (i w + L G)^{-1} b,   Delta M = b^T G b."""
    G = np.asarray(G, float); L = np.asarray(L, float); b = np.asarray(b, float)
    out = []
    for wi in np.atleast_1d(w):
        out.append(MR + 1j * wi * b @ G @ np.linalg.solve(1j * wi * np.eye(len(b)) + L @ G, b))
    return np.array(out)


def coupled_debye_decomposition(G, L, b):
    """For symmetric PSD L and SPD G: rates lambda_k = eig(G^{1/2} L G^{1/2}) (real >= 0)
    and strengths m_k = (Q^T G^{1/2} b)_k^2 >= 0, sum m_k = b^T G b."""
    w_, V = np.linalg.eigh(G)
    Gh = V @ np.diag(np.sqrt(w_)) @ V.T
    lam, Q = np.linalg.eigh(Gh @ L @ Gh)
    m = (Q.T @ Gh @ b) ** 2
    return lam, m


def kk_sum_rule(Mfun, lw_lo=-8, lw_hi=8):
    """(2/pi) int_0^inf Im M(w) dw / w, which must equal M(inf) - M(0) for a causal response."""
    f = lambda lw: np.imag(Mfun(np.exp(lw)))
    val, err = quad(lambda lw: float(np.atleast_1d(f(lw))[0]), lw_lo * np.log(10), lw_hi * np.log(10),
                    limit=800, epsabs=1e-12, epsrel=1e-10)
    return 2.0 / np.pi * val
