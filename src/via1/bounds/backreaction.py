"""Self-consistent mode oscillator with a nonlinearly relaxing fluid element (back-reaction).

Model (units m = 1, M_U = 1, b = 1, so a = Delta M, M_R = 1 - Delta M, omega_U = 1):

    q'' = -(M_U q - a y) + f cos(Omega t)          (mode amplitude q = strain s of the element)
    y'  = -gamma F(lam u) / lam,   u = y - b q      (relaxation, F(x) x >= 0)
    D'  = (a/b) u gamma F(lam u) / lam             (dissipated energy, >= 0)

Mode energy E = q'^2/2 + M_R q^2/2 + (a/2b) u^2, and dE/dt = f cos(Omega t) q' - D'.
The strain s(t) = q(t) is NOT prescribed: relaxation back-reacts on the oscillation.

Two experiments:
  * driven: periodic orbit of period 2 pi/Omega (Newton shooting on the Poincare map, with
    variational equations), diagnostics W = oint D', Fourier amplitudes A_k of q, sphere bound
    (Delta M/2)||q'|| ||q - mean q||, linear peak (pi/2) Delta M A_1^2, harmonic share of W;
  * ring-down: release from q = q0, q' = 0, y = b q0 (relaxed), cycles between successive
    maxima of q; per-cycle dissipated energy vs the same quantities and vs the rigorous
    window bound (Lemma `window` in thmB.tex).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.integrate import solve_ivp

PI2, PI4 = np.pi ** 2, np.pi ** 4
from .rate_laws import MURCA_C, murca
XCAP = 60.0          # cap on lam*u inside exp (never reached in the scans; guards overflow)


# ----------------------------------------------------------------------------- rate laws
def law(name: str, k: float = 3.0):
    """Return (F, dF, G) with G(x) = int_0^x F (used for the window bound)."""
    c1, c2, c3 = MURCA_C
    if name == "linear":
        return (lambda x: x, lambda x: np.ones_like(np.asarray(x, float)), lambda x: 0.5 * x * x)
    if name == "murca":
        return (murca,
                lambda x: 1 + 3*c1*x**2 + 5*c2*x**4 + 7*c3*x**6,
                lambda x: x**2/2 + c1*x**4/4 + c2*x**6/6 + c3*x**8/8)
    if name == "quintic":
        return (lambda x: x * (1 + c1 * x ** 2 + c2 * x ** 4),
                lambda x: 1 + 3 * c1 * x ** 2 + 5 * c2 * x ** 4,
                lambda x: 0.5 * x ** 2 + 0.25 * c1 * x ** 4 + c2 * x ** 6 / 6.0)
    if name == "exp":
        return (lambda x: np.expm1(np.minimum(x, XCAP)),
                lambda x: np.exp(np.minimum(x, XCAP)),
                lambda x: np.expm1(np.minimum(x, XCAP)) - x)
    if name == "pow":
        return (lambda x: np.sign(x) * np.abs(x) ** k,
                lambda x: k * np.maximum(np.abs(x), 1e-12) ** (k - 1.0),
                lambda x: np.abs(x) ** (k + 1.0) / (k + 1.0))
    raise ValueError(name)


class Model:
    def __init__(self, dM, gamma, lawname, lam=1.0, k=3.0, f=0.0, Om=1.0):
        assert 0.0 < dM < 1.0
        self.dM, self.a, self.b, self.MU = dM, dM, 1.0, 1.0
        self.MR = 1.0 - dM
        self.gamma, self.lam, self.f, self.Om = gamma, lam, f, Om
        self.F, self.dF, self.G = law(lawname, k)
        self.name = lawname

    # rate in u-units: R(u) = gamma F(lam u)/lam
    def R(self, u):
        return self.gamma * self.F(self.lam * u) / self.lam

    def dR(self, u):
        return self.gamma * self.dF(self.lam * u)

    def Phi(self, u):          # int_0^u F(lam v)/lam dv
        return self.G(self.lam * u) / self.lam ** 2

    deadline = None          # wall-clock cap (time.time() value); exceeded -> TimeoutError

    def rhs(self, t, z):
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeoutError("wall-clock cap exceeded")
        q, p, y = z[0], z[1], z[2]
        u = y - self.b * q
        r = self.R(u)
        return np.array([p, -(self.MU * q - self.a * y) + self.f * np.cos(self.Om * t), -r,
                         (self.a / self.b) * u * r])

    def jac(self, t, z):
        q, y = z[0], z[2]
        u = y - self.b * q
        dr = self.dR(u)
        r = self.R(u)
        J = np.zeros((4, 4))
        J[0, 1] = 1.0
        J[1, 0] = -self.MU; J[1, 2] = self.a
        J[2, 0] = dr * self.b; J[2, 2] = -dr
        g = (self.a / self.b) * (r + u * dr)
        J[3, 0] = -self.b * g; J[3, 2] = g
        return J

    # augmented system with variational equations (for shooting)
    def rhs_var(self, t, Z):
        z = Z[:4]
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeoutError("wall-clock cap exceeded")
        J = self.jac(t, z)[:3, :3]
        Phi = Z[4:].reshape(3, 3)
        return np.concatenate([self.rhs(t, z), (J @ Phi).ravel()])

    def energy(self, q, p, y):
        u = y - self.b * q
        return 0.5 * p ** 2 + 0.5 * self.MR * q ** 2 + 0.5 * (self.a / self.b) * u ** 2


RTOL, ATOL = 1e-10, 1e-12


def _period_map(m: Model, z0, T, var=False):
    if var:
        Z0 = np.concatenate([z0[:3], [0.0], np.eye(3).ravel()])
        sol = solve_ivp(m.rhs_var, (0, T), Z0, method="Radau", rtol=RTOL, atol=ATOL)
        return sol.y[:4, -1], sol.y[4:, -1].reshape(3, 3)
    sol = solve_ivp(m.rhs, (0, T), np.concatenate([z0[:3], [0.0]]), method="Radau", rtol=RTOL, atol=ATOL,
                    jac=m.jac)
    return sol.y[:, -1], None


def linear_guess(m: Model):
    """Steady state of the linearised law (gamma_eff = gamma F'(0) lam^0) as Newton guess."""
    ge = m.gamma * float(m.dF(np.array(0.0)))
    ge = ge if np.isfinite(ge) and ge > 0 else m.gamma
    Om = m.Om
    Mw = m.MR + m.dM * 1j * Om / (ge + 1j * Om)
    qh = m.f / (Mw - Om ** 2)                       # q = Re(qh e^{i Om t})
    yh = ge * m.b * qh / (ge + 1j * Om)
    return np.array([qh.real, (1j * Om * qh).real, yh.real])


def periodic_orbit(m: Model, maxit=30, tol=1e-11):
    """Newton shooting for the T-periodic orbit (T = 2 pi/Omega). Returns z0 and convergence flag."""
    T = 2 * np.pi / m.Om
    z = linear_guess(m)
    # a few transient periods help strongly nonlinear laws
    for attempt in range(3):
        for it in range(maxit):
            zT, Ph = _period_map(m, z, T, var=True)
            res = zT[:3] - z
            if np.max(np.abs(res)) < tol * (1 + np.max(np.abs(z))):
                return z, True, it
            try:
                dz = np.linalg.solve(Ph - np.eye(3), -res)
            except np.linalg.LinAlgError:
                break
            # damped Newton
            lam_ = 1.0
            n0 = np.max(np.abs(res))
            for _ in range(8):
                zn = z + lam_ * dz
                zTn, _u = _period_map(m, zn, T)
                if np.max(np.abs(zTn[:3] - zn)) < n0:
                    break
                lam_ *= 0.5
            z = zn
        # fallback: integrate transients from current point, then retry
        for _ in range(20 * (attempt + 1)):
            z = _period_map(m, z, T)[0][:3]
    return z, False, maxit


def fourier_diag(m: Model, z0, N=4096):
    """Diagnostics on the periodic orbit starting at z0 (time 0)."""
    T = 2 * np.pi / m.Om
    t = np.linspace(0, T, N, endpoint=False)
    sol = solve_ivp(m.rhs, (0, T), np.concatenate([z0, [0.0]]), method="Radau", rtol=RTOL, atol=ATOL,
                    jac=m.jac, t_eval=np.append(t, T))
    q, p, y, D = sol.y[0, :-1], sol.y[1, :-1], sol.y[2, :-1], sol.y[3, -1]
    W = D                                                    # dissipated per period
    u = y - m.b * q
    Win = np.sum(m.f * np.cos(m.Om * t) * p) * T / N         # input work (spectral quadrature)
    cq = np.fft.rfft(q) / N
    cu = np.fft.rfft(u) / N
    Ak = 2 * np.abs(cq[1:])                                  # A_k, k = 1..N/2
    kk = np.arange(1, len(Ak) + 1)
    # W = -a oint u qdot dt = sum_k W_k
    cqd = 1j * kk * m.Om * cq[1:]
    Wk = -m.a * T * 2 * np.real(cu[1:] * np.conj(cqd))
    qd_norm = np.sqrt(np.sum(p ** 2) * T / N)
    q_norm = np.sqrt(np.sum((q - q.mean()) ** 2) * T / N)
    sphere = 0.5 * m.dM * qd_norm * q_norm
    A1 = Ak[0]
    Wlin1 = 0.5 * np.pi * m.dM * A1 ** 2
    Hfac = np.sqrt(np.sum(Ak ** 2) * np.sum(kk ** 2 * Ak ** 2)) / A1 ** 2
    X = np.sum(kk[1:] ** 2 * Ak[1:] ** 2) / A1 ** 2
    return {"W": W, "W_input": Win, "W_lin1": Wlin1, "sphere": sphere, "A1": A1,
            "A2_A1": Ak[1] / A1, "A3_A1": Ak[2] / A1, "H": Hfac, "X_harm": X,
            "W_harm_frac": float((W - Wk[0]) / W) if W > 0 else 0.0,
            "lam_umax": float(m.lam * np.max(np.abs(u))),
            "ratio_lin1": W / Wlin1, "ratio_sphere": W / sphere}


def eta_bound(dM, Om, MU=1.0, kmax=200):
    """eta = Delta M / min_{k>=2} |M_U - k^2 Omega^2| and the rigorous H ceiling."""
    k = np.arange(2, kmax + 1)
    den = np.min(np.abs(MU - k ** 2 * Om ** 2))
    eta = dM / den if den > 0 else np.inf
    Hb = np.sqrt(1 - 0.75 * eta ** 2) / (1 - eta ** 2) if eta < 1 else np.inf
    return eta, Hb


# ----------------------------------------------------------------------------- ring-down
def ringdown(m: Model, q0=1.0, ncyc=40, tmax_periods=400, Ns=2048):
    """Free decay; per-cycle diagnostics between successive maxima of q (q' = 0, q' decreasing)."""
    m.f = 0.0
    z0 = np.array([q0, 0.0, m.b * q0, 0.0])
    E0 = m.energy(q0, 0.0, m.b * q0)

    def ev(t, z):
        return z[1]
    ev.direction = -1.0
    ev.terminal = ncyc + 2          # stop after enough maxima (cycles beyond ncyc are not used)
    tmax = tmax_periods * 2 * np.pi / np.sqrt(m.MR)

    def small(t, z):
        return m.energy(z[0], z[1], z[2]) - 1e-10 * E0
    small.terminal = True
    sol = solve_ivp(m.rhs, (0, tmax), z0, method="Radau", rtol=RTOL, atol=ATOL, jac=m.jac,
                    dense_output=True, events=(ev, small))
    tmax_ = sol.t_events[0]
    tm = np.concatenate([[0.0], tmax_[tmax_ > 1e-9]])[: ncyc + 1]
    rows = []
    for i in range(len(tm) - 1):
        t0, t1 = tm[i], tm[i + 1]
        tt = np.linspace(t0, t1, Ns + 1)
        Z = sol.sol(tt)
        q, p, y, D = Z
        u = y - m.b * q
        Tc = t1 - t0
        wtr = np.full(Ns + 1, Tc / Ns); wtr[0] *= 0.5; wtr[-1] *= 0.5
        Dc = D[-1] - D[0]
        qbar = np.sum(wtr * q) / Tc
        qd_n = np.sqrt(np.sum(wtr * p ** 2))
        qc_n = np.sqrt(np.sum(wtr * (q - qbar) ** 2))
        A1 = 2 * np.abs(np.sum(wtr * (q - qbar) * np.exp(-2j * np.pi * (tt - t0) / Tc))) / Tc
        Wlin1 = 0.5 * np.pi * m.dM * A1 ** 2
        sphere = 0.5 * m.dM * qd_n * qc_n
        dPhi = m.Phi(u[-1]) - m.Phi(u[0])
        wn2 = 0.25 * m.b ** 2 * qd_n ** 2 - m.gamma * dPhi
        sc = q - qbar
        bnd = (-m.a * (u[-1] * sc[-1] - u[0] * sc[0]) - 0.25 * m.a * m.b * (sc[-1] ** 2 - sc[0] ** 2)
               - 0.5 * (m.a / m.b) * (u[-1] ** 2 - u[0] ** 2))
        window = m.a * qc_n * np.sqrt(max(wn2, 0.0)) + bnd
        E_start = m.energy(q[0], p[0], y[0]); E_end = m.energy(q[-1], p[-1], y[-1])
        rows.append({"cycle": i, "Tc": Tc, "A1": A1, "Dc": Dc, "dE": E_start - E_end, "W_lin1": Wlin1,
                     "sphere": sphere, "window_bound": window, "H": sphere / Wlin1,
                     "ratio_lin1": Dc / Wlin1, "ratio_sphere": Dc / sphere, "ratio_window": Dc / window,
                     "lam_umax": float(m.lam * np.max(np.abs(u))), "E_start_over_E0": E_start / E0})
    return rows, E0
