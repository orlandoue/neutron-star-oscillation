"""Urca rates beyond the Fermi-surface approximation and the finite-T beta-equilibrium shift mu_Delta.

References (read from the arXiv PDFs, 2026-11-29/30):
  [AH18]   M. G. Alford & S. P. Harris, PRC 98, 065806 (2018), arXiv:1803.00662 (APR, NR nucleons).
  [AHHZ21] M. G. Alford, A. Haber, S. P. Harris & Z. Zhang, Universe 7, 399 (2021), arXiv:2108.03324
           (IUF / SFHo, relativistic nucleons).  Eq. numbers below refer to [AHHZ21] unless stated.

Neutrino-transparent npe (or np mu) matter.  Direct Urca (dU):
    neutron decay  n -> p l nubar :  Gamma_nd ,   electron capture  p l -> n nu :  Gamma_ec
evaluated over the FULL phase space (Eqs. (9), (12), (B1)-(B34)), with the nucleon dispersion relations of
the EoS at temperature T:
    RMF (DD2, IUF, NL3, FSU2):  E_N = sqrt(k^2 + m*^2) + U_N       (Eq. (8)),  relativistic matrix element
        sum|M|^2 = 32 G^2 [(gA^2-1) m*_n m*_p (k_e.k_nu) + (gA-1)^2 (k_e.k_n)(k_p.k_nu)
                           + (1+gA)^2 (k_p.k_e)(k_n.k_nu)]     (Eq. (B2), 4-vectors k = (E*, k))
    Skyrme (SLy4):  E_N = m_N + U_N + k^2/(2 m*_N)  (Skyrme quasiparticles), non-relativistic matrix element
        M = 1 + 3gA^2 + (1-gA^2) k_e.k_nu/(E_e E_nu)      ([AH18] Eq. (8), [AHHZ21] Eq. (33))
Fermi-Dirac factors at the EoS chemical potentials; no neutrino blocking (transparent).

Exact reduction used here (equivalent to [AH18] App. C / [AHHZ21] App. B, derived independently):
    Gamma = G^2 T^3/(8 pi^5) Int dx_n dx_p dx_l  D_n D_p E_l E_nu  F_FD(x)  Int_{t-}^{t+} dt <M>_ze
  x_i = (E_i - mu_i)/T;  D = E* (relativistic) or m* (NR) [k dk = D dE];  t = |k_n - k_p| replaces z_p,
  t in [max(|k_n-k_p|, |E_nu-k_l|), min(k_n+k_p, E_nu+k_l)]  (triangle conditions);
  the z_e integral has the weight 1/sqrt((z+ - z)(z - z-)) and a polynomial (degree <= 2) numerator, so
  2-node Gauss-Chebyshev is EXACT; <M>_ze is the Chebyshev mean.  The x_p integral (innermost) is done
  between the exact kinematic limits (bisection), so the integrand is smooth on each panel.
  nd:  F = f(x_n) f(-x_p) f(-x_l),  E_nu = T(x_n - x_p - x_l) + Dmu
  ec:  F = f(-x_n) f(x_p) f(x_l),   E_nu = T(x_p + x_l - x_n) - Dmu,      Dmu = mu_n - mu_p - mu_l.
Modified Urca: Fermi-surface approximation with the deviation xi = Dmu/T (Eqs. (17)-(24), (C14)-(C19);
  [AH18] App. B), relativistic E*_F (RMF) or Landau m* (Skyrme) in the prefactors.
Constants: G = G_F cos(theta_C), G_F = 1.166e-11 MeV^-2, theta_C = 13.04 deg (Eq. (B2) text); gA = 1.26
  ([AH18]); f_piNN = 1; m_pi = 139.57 MeV.  (G^2 cancels in mu_Delta.)
Equilibrium (true, neutrino-transparent): Gamma_nd(dU+mU) = Gamma_ec(dU+mU) at fixed (n, T)
  -> Dmu = mu_Delta(n, T) (Eq. (7)).
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from .constants import HBARC, PI2, ME, MMU
from .fermi import rfg_mu_from_n, eta_from_F12

GF = 1.166e-11
THETA_C = np.deg2rad(13.04)
G2 = (GF * np.cos(THETA_C)) ** 2          # MeV^-4
GA = 1.26
MPI = 139.57
F_PINN = 1.0


# ------------------------------------------------------------------ dispersion relations
class Disp:
    """Single-particle dispersion at a thermodynamic state. kind 'rel': E = sqrt(k^2+ms^2) + U;
    kind 'nr': E = c0 + k^2/(2 ms). mu: chemical potential (MeV, incl. rest mass). k in MeV."""

    def __init__(self, kind, ms, U, mu, n):
        self.kind, self.ms, self.U, self.mu, self.n = kind, float(ms), float(U), float(mu), float(n)

    def E(self, k):
        if self.kind == "rel":
            return np.sqrt(k * k + self.ms ** 2) + self.U
        return self.U + k * k / (2 * self.ms)

    def Emin(self):
        return self.E(0.0)

    def k_of_E(self, E):
        if self.kind == "rel":
            es = np.maximum(E - self.U, self.ms)
            return np.sqrt(np.maximum(es * es - self.ms ** 2, 0.0))
        return np.sqrt(np.maximum(2 * self.ms * (E - self.U), 0.0))

    def Estar(self, k):
        """Energy entering the matrix element / density of states D (k dk = D dE)."""
        if self.kind == "rel":
            return np.sqrt(k * k + self.ms ** 2)
        return np.full_like(np.asarray(k, float), self.ms)

    def kF(self):
        return (3 * PI2 * self.n) ** (1 / 3) * HBARC


def lepton_disp(n_l, m_l, T):
    mu = float(rfg_mu_from_n(n_l, m_l, T))
    return Disp("rel", m_l, 0.0, mu, n_l)


def nucleon_disps(nuc, nn, np_, T):
    """Dispersion relations of neutron and proton at (nn, np, T) for the via1 nucleon models."""
    st = nuc.nucleons(nn, np_, T)
    g = lambda key: float(np.ravel(st[key])[0])
    if getattr(nuc, "relativistic", False):
        if "Phi" in st and hasattr(nuc, "p") and isinstance(nuc.p, dict) and "nsat" in nuc.p:   # DD-RMF
            msn, msp = nuc.mn - g("Phi"), nuc.mp - g("Phi")
        else:
            msn = msp = g("mstar")
        out = []
        for nq, ms, mu in ((nn, msn, g("mu_n")), (np_, msp, g("mu_p"))):
            nu = float(rfg_mu_from_n(nq, ms, T))       # effective chemical potential (incl. m*)
            out.append(Disp("rel", ms, mu - nu, mu, nq))
        return out
    # Skyrme quasiparticles: E = mN + U + K k^2, K = hbar^2/2m* ; mu = mN + T eta + U
    p = nuc.p; n = nn + np_
    out = []
    for nq, key in ((nn, "mu_n"), (np_, "mu_p")):
        K = p["h2m"] + nuc.C1 * n + nuc.C2 * nq             # MeV fm^2
        ms = HBARC ** 2 / (2 * K)                            # MeV
        lam = T / K
        eta = float(eta_from_F12(2 * PI2 * nq / lam ** 1.5))
        mu = g(key)
        c0 = mu - T * eta                                    # = mN + U
        out.append(Disp("nr", ms, c0, mu, nq))
    return out


# ------------------------------------------------------------------ direct Urca, full phase space
_XG = {}


def _gl(n):
    if n not in _XG:
        _XG[n] = np.polynomial.legendre.leggauss(n)
    return _XG[n]


def _panels(a, b, P, ng):
    """GL nodes/weights on P equal panels of [a, b] (arrays broadcast; zero weight if b <= a)."""
    x, w = _gl(ng)
    L = np.maximum(b - a, 0.0)
    h = L / P
    j = np.arange(P)
    left = a[..., None] + h[..., None] * j                         # (..., P)
    nodes = left[..., None] + 0.5 * h[..., None, None] * (x + 1)   # (..., P, ng)
    wts = 0.5 * h[..., None, None] * w * np.ones_like(nodes)
    return nodes.reshape(nodes.shape[:-2] + (-1,)), wts.reshape(wts.shape[:-2] + (-1,))


def _ang(kn, kp, kl, Enu, Esn, Esp, El, msn, msp, sgn, rel, nt):
    """Int dt <M>_ze over the allowed t-range (Gauss-Legendre nt nodes x exact 2-node Chebyshev)."""
    tlo = np.maximum(np.abs(kn - kp), np.abs(Enu - kl))
    thi = np.minimum(kn + kp, Enu + kl)
    ok = (thi > tlo) & (Enu > 0)
    tx, tw = _gl(nt)
    half = 0.5 * np.where(ok, thi - tlo, 0.0)
    mid = 0.5 * (thi + tlo)
    acc = 0.0
    cz = np.cos(np.pi / 4)
    for xi, wi in zip(tx, tw):
        t = mid + half * xi
        zp = np.clip((kn * kn + kp * kp - t * t) / (2 * kn * kp), -1.0, 1.0)
        sp = np.sqrt(np.maximum(1 - zp * zp, 0.0))
        a = Enu * Enu - kn * kn - kp * kp - kl * kl + 2 * kn * kp * zp
        b = 2 * kl * (kn - kp * zp)
        c = 2 * kp * kl * sp
        bc = b * b + c * c
        disc = np.sqrt(np.maximum(bc - a * a, 0.0))
        zm = -a * b / bc
        zh = c * disc / bc
        Msum = 0.0
        for s in (cz, -cz):
            ze = np.clip(zm + zh * s, -1.0, 1.0)
            # vectors: kn=(0,0,kn), kp=kp(sp,0,zp), ke=(kex, key, kl ze), kex = (Enu^2-R)/(2 kp sp)
            ken = kl * ze * kn                                      # ke.kn (3-vectors)
            R_minus = a + b * ze                                    # = Enu^2 - R
            kex = np.where(sp > 0, R_minus / (2 * kp * np.where(sp > 0, sp, 1.0)), 0.0)
            kep = kp * (sp * kex + zp * kl * ze)                    # ke.kp
            knp = kn * kp * zp
            # neutrino 3-momentum: knu = sgn (kn - kp - ke)
            kenu = sgn * (ken - kep - kl * kl)
            knnu = sgn * (kn * kn - knp - ken)
            kpnu = sgn * (knp - kp * kp - kep)
            if rel:
                d_enu = El * Enu - kenu
                d_en = El * Esn - ken
                d_pnu = Esp * Enu - kpnu
                d_pe = Esp * El - kep
                d_nnu = Esn * Enu - knnu
                M = ((GA * GA - 1) * msn * msp * d_enu + (GA - 1) ** 2 * d_en * d_pnu
                     + (1 + GA) ** 2 * d_pe * d_nnu) / (Esn * Esp * El * Enu)
            else:
                M = 1 + 3 * GA * GA + (1 - GA * GA) * kenu / (El * Enu)
            Msum = Msum + 0.5 * M
        acc = acc + wi * half * Msum
    return np.where(ok, acc, 0.0)


def dU_rate(proc, dn, dp, dl, T, X=36.0, n_out=64, P_in=24, ng_in=4, nt=5, nbis=40, want_Q=False, matrix="auto"):
    """Direct Urca rate [MeV^4] (and optionally emissivity Q [MeV^5]) for proc in {'nd', 'ec'}.
    matrix: 'auto' (relativistic for RMF, NR for Skyrme), 'nr' or 'rel' (diagnostics)."""
    rel = (dn.kind == "rel") if matrix == "auto" else (matrix == "rel")
    Dmu = dn.mu - dp.mu - dl.mu
    sgn = 1.0 if proc == "nd" else -1.0
    # outer grids (x_n, x_l): GL panels on [max(-X, xmin), X]
    def outer(d):
        lo = max(-X, (d.Emin() - d.mu) / T + 1e-9)
        xs, ws = _panels(np.array([lo]), np.array([X]), n_out // 4, 4)
        return xs[0], ws[0]
    xn, wn = outer(dn); xl, wl = outer(dl)
    XN, XL = np.meshgrid(xn, xl, indexing="ij")
    WN, WL = np.meshgrid(wn, wl, indexing="ij")
    En = dn.mu + T * XN; kn = np.maximum(dn.k_of_E(En), 1e-9)
    Ell = dl.mu + T * XL; kl = np.maximum(dl.k_of_E(Ell), 1e-9)
    xp_lo = max(-X, (dp.Emin() - dp.mu) / T + 1e-9)

    def Enu_of(xp):
        if proc == "nd":
            return T * (XN[..., None] - xp - XL[..., None]) + Dmu
        return T * (xp + XL[..., None] - XN[..., None]) - Dmu

    def G(xp):
        kp = dp.k_of_E(dp.mu + T * xp)
        Enu = Enu_of(xp)
        knb, klb = kn[..., None], kl[..., None]
        c1 = Enu
        c2 = Enu + klb - np.abs(knb - kp)
        c3 = knb + kp - np.abs(Enu - klb)
        return np.minimum(np.minimum(c1, c2), c3)

    grid = np.linspace(xp_lo, X, 97)
    Gg = G(np.broadcast_to(grid, XN.shape + grid.shape))
    pos = Gg > 0
    has = pos.any(-1)
    i_first = np.argmax(pos, -1)
    i_last = len(grid) - 1 - np.argmax(pos[..., ::-1], -1)
    ninterior_gap = (pos.sum(-1) != (i_last - i_first + 1)) & has
    a = grid[i_first]; b = grid[i_last]
    # refine edges by bisection (G<=0 outside, >0 inside)
    lo_a = np.where(i_first > 0, grid[np.maximum(i_first - 1, 0)], grid[0]); hi_a = a.copy()
    lo_b = b.copy(); hi_b = np.where(i_last < len(grid) - 1, grid[np.minimum(i_last + 1, len(grid) - 1)], grid[-1])
    for _ in range(nbis):
        m = 0.5 * (lo_a + hi_a); gm = G(m[..., None])[..., 0] > 0
        hi_a = np.where(gm, m, hi_a); lo_a = np.where(gm, lo_a, m)
        m = 0.5 * (lo_b + hi_b); gm = G(m[..., None])[..., 0] > 0
        lo_b = np.where(gm, m, lo_b); hi_b = np.where(gm, hi_b, m)
    a = np.where(i_first > 0, hi_a, grid[0]); b = np.where(i_last < len(grid) - 1, lo_b, grid[-1])
    b = np.where(has, b, a)
    xp, wp = _panels(a, b, P_in, ng_in)                  # (Nn, Nl, P*ng)
    Ep = dp.mu + T * xp; kp = np.maximum(dp.k_of_E(Ep), 1e-9)
    Enu = Enu_of(xp)
    knb, klb = np.broadcast_to(kn[..., None], xp.shape), np.broadcast_to(kl[..., None], xp.shape)
    Esn = dn.Estar(knb); Esp = dp.Estar(kp); El = np.broadcast_to(Ell[..., None], xp.shape)
    with np.errstate(divide="ignore", invalid="ignore"):       # masked (kinematically closed) points
        angI = _ang(knb, kp, klb, Enu, Esn, Esp, El, dn.ms, dp.ms, sgn, rel, nt)
    XNb = XN[..., None]; XLb = XL[..., None]
    if proc == "nd":
        F = expit(-XNb) * expit(xp) * expit(XLb)
    else:
        F = expit(XNb) * expit(-xp) * expit(-XLb)
    integ = Esn * Esp * El * np.maximum(Enu, 0) * F * angI
    W = (WN * WL)[..., None] * wp
    pref = G2 * T ** 3 / (8 * np.pi ** 5)
    rate = pref * float(np.sum(W * integ))
    if want_Q:
        return rate, pref * float(np.sum(W * integ * np.maximum(Enu, 0))), int(ninterior_gap.sum())
    return rate


def dU_rate_FS(dn, dp, dl):
    """Fermi-surface dU rate above threshold, [AH18] Eq. (9) with D = E*_F (RMF) / m* (Skyrme):
    Gamma = A_dU G^2 (1+3 gA^2) D_n D_p k_Fe T^5 (theta_dU) / T^5 factor returned per T^5."""
    AdU = 3 * (PI2 * 1.2020569031595942 + 15 * 1.0369277551433699) / (16 * np.pi ** 5)
    kn, kp, ke = dn.kF(), dp.kF(), dl.kF()
    th = 1.0 if kn < kp + ke else 0.0
    return AdU * G2 * (1 + 3 * GA ** 2) * float(dn.Estar(kn)) * float(dp.Estar(kp)) * ke * th


# ------------------------------------------------------------------ modified Urca (Fermi surface)
def _F(xi):
    """F(xi) of Eq. (18) ([AH18] Eq. (B1)), via mpmath polylogarithms."""
    import mpmath as mp
    z = -mp.e ** xi
    L = {k: mp.polylog(k, z) for k in range(3, 8)}
    v = (-(xi ** 4 + 10 * mp.pi ** 2 * xi ** 2 + 9 * mp.pi ** 4) * L[3] + 12 * (xi ** 3 + 5 * mp.pi ** 2 * xi) * L[4]
         - 24 * (3 * xi ** 2 + 5 * mp.pi ** 2) * L[5] + 240 * xi * L[6] - 360 * L[7])
    return float(v)


def _theta_n(kn, kp, ke):
    return 1.0 if kn > kp + ke else 1 - 3 / 8 * (kp + ke - kn) ** 2 / (kp * ke)


def _theta_p(kn, kp, ke):
    if kn > 3 * kp + ke:
        return 0.0
    if kn > 3 * kp - ke:
        return (3 * kp + ke - kn) ** 2 / (kn * ke)
    if kn > kp + ke:
        return 4 * (3 * kp - kn) / kn
    return 2 + 3 * (2 * kp - kn) / ke - 3 * (kp - ke) ** 2 / (kn * ke)


def mU_rates(dn, dp, dl, T):
    """(nd, ec) modified-Urca rates [MeV^4], n- plus p-spectator, Eqs. (17)-(24).
    Massive lepton (muon): the lepton phase space k^2 dk times the 1/E_l^2 of the matrix element (C1) gives
    (k_Fl/E_Fl) dE_l instead of dE_l, so the electron formula is multiplied by k_Fl/E_Fl (=1 for electrons
    up to m_e^2/k_F^2), with the theta functions evaluated at k_Fl."""
    kn, kp, ke = dn.kF(), dp.kF(), dl.kF()
    lep = ke / float(dl.Estar(ke)) if dl.ms > 1.0 else 1.0
    En, Ep = float(dn.Estar(kn)), float(dp.Estar(kp))
    xi = (dn.mu - dp.mu - dl.mu) / T
    c = G2 * GA ** 2 * F_PINN ** 4 / MPI ** 4 * T ** 7 / (64 * np.pi ** 9)
    An = 7 * c * En ** 3 * Ep * kn ** 4 * kp / (kn ** 2 + MPI ** 2) ** 2 * _theta_n(kn, kp, ke)
    Ap = c * Ep ** 3 * En * (kn - kp) ** 4 * kn / ((kn - kp) ** 2 + MPI ** 2) ** 2 * _theta_p(kn, kp, ke)
    Fp, Fm = _F(xi), _F(-xi)
    return lep * (An + Ap) * Fp, lep * (An + Ap) * Fm


# ------------------------------------------------------------------ true equilibrium
def disps_at(matter, n, T, Y):
    """Dispersions (n, p, e[, mu]) for a via1 Matter in regime 'npe' / 'npemu' at (n, T, Y)."""
    Y = np.atleast_1d(Y)
    if hasattr(matter, "urca_disps"):          # tabulated matter (rev6_shift_compose.CompOSEUrcaMatter)
        return matter.urca_disps(n, T, Y)
    Ye = float(Y[0]); Ymu = float(Y[1]) if matter.regime == "npemu" else 0.0
    Yp = Ye + Ymu
    dn, dp = nucleon_disps(matter.nuc, n * (1 - Yp), n * Yp, T)
    de = lepton_disp(n * Ye, ME, T)
    out = [dn, dp, de]
    if matter.regime == "npemu":
        out.append(lepton_disp(n * Ymu, MMU, T))
    return out


def Y_at_dmu(matter, n, T, d, Y0=None):
    """npe: composition with mu_n - mu_p - mu_e = d at (n, T)."""
    f = lambda y: float(matter.state(n, T, np.array([y]))["dmu"][0]) - d
    lo, hi = getattr(matter, "Y_bracket", (1e-4, 0.5))     # tables: their Y_q range
    return np.array([brentq(f, lo, hi, xtol=1e-14, rtol=1e-13)])


def rates_npe(matter, n, T, Y, quad=None, mU=True):
    dn, dp, de = disps_at(matter, n, T, Y)[:3]
    q = quad or {}
    r = dict(dU_nd=dU_rate("nd", dn, dp, de, T, **q), dU_ec=dU_rate("ec", dn, dp, de, T, **q))
    if mU:
        r["mU_nd"], r["mU_ec"] = mU_rates(dn, dp, de, T)
    else:
        r["mU_nd"] = r["mU_ec"] = 0.0
    r["dmu"] = dn.mu - dp.mu - de.mu
    return r


def mu_delta(matter, n, T, quad=None, mU=True, xtol=2e-4, bracket=None, return_info=False, guess=None):
    """True (neutrino-transparent) beta equilibrium in npe matter: root in d = mu_n - mu_p - mu_e of
    ln[Gamma_ec(dU+mU)/Gamma_nd(dU+mU)] = 0 at fixed (n, T).  Returns mu_Delta [MeV]."""
    assert matter.regime == "npe"
    cache = {}

    def r(d):
        Y = Y_at_dmu(matter, n, T, d)
        rr = rates_npe(matter, n, T, Y, quad, mU)
        cache[d] = (Y, rr)
        return np.log((rr["dU_ec"] + rr["mU_ec"]) / (rr["dU_nd"] + rr["mU_nd"]))

    # safeguarded secant (r is smooth and nearly linear in d), falls back to brentq on a bracket
    d0 = guess if guess is not None else 3.0 * T
    d1 = d0 + 0.5 * T
    f0, f1 = r(d0), r(d1)
    lo = hi = None
    pts = [(d0, f0), (d1, f1)]
    d = None
    for _ in range(25):
        for (x, fx) in pts:
            if fx > 0 and (lo is None or x > lo[0]):
                lo = (x, fx)
            if fx < 0 and (hi is None or x < hi[0]):
                hi = (x, fx)
        if f1 == f0:
            break
        dn = d1 - f1 * (d1 - d0) / (f1 - f0)
        if lo is not None and hi is not None and not (min(lo[0], hi[0]) < dn < max(lo[0], hi[0])):
            dn = 0.5 * (lo[0] + hi[0])
        dn = float(np.clip(dn, d1 - 10 * T, d1 + 10 * T))
        if abs(dn - d1) < xtol:
            d = dn
            break
        d0, f0 = d1, f1
        d1, f1 = dn, r(dn)
        pts = [(d1, f1)]
    if d is None:
        lo_, hi_ = bracket if bracket else (-0.5 * T, 6.0 * T + 5.0)
        flo, fhi = r(lo_), r(hi_)
        while flo < 0:
            lo_ -= 2 * T; flo = r(lo_)
        while fhi > 0:
            hi_ += 3 * T; fhi = r(hi_)
        d = brentq(r, lo_, hi_, xtol=xtol, rtol=1e-10)
    if return_info:
        if d in cache:
            Y, rr = cache[d]
        else:
            Y = Y_at_dmu(matter, n, T, d); rr = rates_npe(matter, n, T, Y, quad, mU)
        return d, dict(Y=Y, **rr)
    return d


_J5 = {}


def mU_mean_Enu_over_T(xi):
    """<E_nu>/T for Fermi-surface modified Urca neutron decay at deviation xi (electron capture: use -xi).
    Rate ~ Int_0^inf dx x^2 J(x - xi) (Eq. (C9)), emissivity ~ T Int x^3 J(x - xi), J = 5-fold convolution of
    Fermi functions f(x) = 1/(1+e^x) evaluated at argument (x_nu - xi) [numerical, grid step 0.01]."""
    if "J" not in _J5:
        y = np.arange(-80, 80, 0.01)
        f = expit(-y)
        J = f.copy()
        for _ in range(4):
            J = np.convolve(J, f, mode="same") * 0.01
        _J5["J"] = (y, J)
    y, J = _J5["J"]
    x = np.arange(0, 120, 0.01)
    # delta(sum x_i - x_nu + xi) with x_i -> -x_i symmetry: weight J evaluated at (x_nu - xi)... f(x) products
    Jx = np.interp(x - xi, y, J, left=J[0], right=0.0)
    return float(np.trapezoid(x ** 3 * Jx, x) / np.trapezoid(x ** 2 * Jx, x))


# ------------------------------------------------------------------ npe mu: two Urca balances
def Y_at_dmu2(matter, n, T, d, Y0):
    """npemu: (Y_e, Y_mu) with (mu_n-mu_p-mu_e, mu_n-mu_p-mu_mu) = d at (n, T) (2D Newton, FD Jacobian)."""
    Y = np.array(Y0, float)
    for _ in range(60):
        h = 1e-7 * np.maximum(np.abs(Y), 1e-4)
        pts = np.array([Y, Y + [h[0], 0], Y + [0, h[1]]])
        st = matter.state(n, T, pts)
        r = st["dmu"] - d
        Jm = np.column_stack([(r[1] - r[0]) / h[0], (r[2] - r[0]) / h[1]])
        dY = np.linalg.solve(Jm, r[0])
        lam = 1.0
        while np.any(Y - lam * dY <= 0) and lam > 1e-4:
            lam *= 0.5
        Y = Y - lam * dY
        if np.all(np.abs(lam * dY) < 1e-14 * np.maximum(Y, 1e-6)):
            break
    return Y


def rates_npemu(matter, n, T, Y, quad=None):
    dn, dp, de, dm = disps_at(matter, n, T, Y)
    q = quad or {}
    out = {}
    for lab, dl in (("e", de), ("mu", dm)):
        out[f"dU_nd_{lab}"] = dU_rate("nd", dn, dp, dl, T, **q)
        out[f"dU_ec_{lab}"] = dU_rate("ec", dn, dp, dl, T, **q)
        out[f"mU_nd_{lab}"], out[f"mU_ec_{lab}"] = mU_rates(dn, dp, dl, T)
    return out


def mu_delta_npemu(matter, n, T, quad=None, xtol=2e-5, guess=None, return_info=False):
    """npe mu, neutrino-transparent steady state with SEPARATE electron and muon Urca balances
    Gamma_nd^l = Gamma_ec^l (l = e, mu); purely leptonic mu <-> e conversions are neglected (as in AH18, Sec. V).
    Returns (mu_Delta^e, mu_Delta^mu) = steady values of (mu_n-mu_p-mu_e, mu_n-mu_p-mu_mu).  Broyden iteration."""
    assert matter.regime == "npemu"
    Ystate = {"Y": matter.equilibrium_T(n, T)}
    cache = {}

    def R(d):
        Y = Y_at_dmu2(matter, n, T, d, Ystate["Y"]); Ystate["Y"] = Y
        rr = rates_npemu(matter, n, T, Y, quad)
        cache[tuple(d)] = (Y, rr)
        return np.array([np.log((rr["dU_ec_e"] + rr["mU_ec_e"]) / (rr["dU_nd_e"] + rr["mU_nd_e"])),
                         np.log((rr["dU_ec_mu"] + rr["mU_ec_mu"]) / (rr["dU_nd_mu"] + rr["mU_nd_mu"]))])

    d = np.array(guess if guess is not None else [3.0 * T, 3.0 * T], float)
    f = R(d)
    # initial Jacobian by finite differences
    Jm = np.zeros((2, 2))
    for j in range(2):
        dd = d.copy(); dd[j] += 0.3 * T
        Jm[:, j] = (R(dd) - f) / (0.3 * T)
    for _ in range(30):
        step = -np.linalg.solve(Jm, f)
        step = np.clip(step, -8 * T, 8 * T)
        dn_ = d + step
        if np.all(np.abs(step) < xtol):
            d = dn_
            break
        fn = R(dn_)
        Jm = Jm + np.outer(fn - f - Jm @ step, step) / (step @ step)
        d, f = dn_, fn
    if return_info:
        key = tuple(d)
        if key in cache:
            Y, rr = cache[key]
        else:
            Y = Y_at_dmu2(matter, n, T, d, Ystate["Y"]); rr = rates_npemu(matter, n, T, Y, quad)
        return d, dict(Y=Y, **rr)
    return d
