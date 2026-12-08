"""Charge-neutral nucleon + lepton matter, beta equilibrium, and the relaxation strength Delta M.

Configurations (`regime`):
  'npe'      : Y = (Y_e,)          Y_p = Y_e;             delta mu = mu_n - mu_p - mu_e
  'npemu'    : Y = (Y_e, Y_mu)     Y_p = Y_e + Y_mu;      delta mu_e = mu_n-mu_p-mu_e, delta mu_mu = mu_n-mu_p-mu_mu
  'trapped'  : Y = (Y_e,), fixed Y_L (electron flavour), Y_nu = Y_L - Y_e, Y_p = Y_e;
               delta mu = mu_n + mu_nu - mu_p - mu_e.   (muon flavour not included in this regime)
  'trapped_mu': Y = (Y_e, Y_mu), fixed Y_Le = Y_e + Y_nue and Y_Lmu = Y_mu + Y_numu (net; default 0),
               Y_p = Y_e + Y_mu; ideal muons and massless nu_mu (+ antineutrinos);
               delta mu_e = mu_n + mu_nue - mu_p - mu_e,  delta mu_mu = mu_n + mu_numu - mu_p - mu_mu.
In every case delta mu_i = -(1/n) d f/d Y_i |_{n,T,Y_j}, so the composition Hessian is symmetric.
Electrons, muons: ideal relativistic gases with antiparticles; nu_e: massless (g=1) with antineutrinos;
photons included at T > 0.  Leptons do not interact with nucleons.  Transparent regime: beta equilibrium
is the "naive" mu_n = mu_p + mu_e (the finite-T correction of Alford & Harris 2018 is not included).

MODULI (all in MeV fm^-3), at a background state (n, T, Y_eq):
  M_U       = n (dP/dn)_{s,Y}              (frozen composition, isentropic; s = entropy per baryon)
  M_R       = n (dP/dn)_{s, delta mu = 0}  (isentropic beta-equilibrium)
  M_U_T, M_R_T : the isothermal counterparts (fixed T instead of fixed s)
  per-channel (npemu): M_R^(i) = equilibrium in channel i only, the other frozen; dM_i = M_U - M_R^(i)
All are computed from ONE Jacobian of F = (P, s/n, delta mu_1..k) w.r.t. (n, T, Y_1..k), using the Schur
complement  M_X = n [P_n - P_q (g_q)^{-1} g_n]  (g = constraints, q = free variables); the P_n term cancels
exactly in Delta M = M_U - M_R, so Delta M carries no cancellation error.  Partial derivatives:
T > 0 (default jac='semi', jacobian_semi.py): exact lepton/photon derivatives + 4th-order differences of the
nucleon part in (n_n, n_p, T); T = 0 or jac='fd': 4th-order central differences of the full state with
relative steps (default 2e-3) (convergence tests in tests/test_eos_moduli.py).  The legacy 'fd' Jacobian has a
truncation error when Y_nu = Y_L - Y_e ~ 0 in trapped matter (origin of the old 1-7 % method spread).  Independent cross-checks: (i) A^2/|B| (Harris 2025 notation,
A = n d dmu/dn|_{s,Y}, B = (1/n) d dmu/dY|_{s,n}); (ii) "path" derivative of P along the solved
equilibrium curve n(1 +- h) (function `moduli_path`).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq, root
from .fermi import rfg, rfg_mu_from_n, massless, massless_mu_from_n
from .constants import ME, MMU, HBARC, PI2


def photons(T):
    T = np.asarray(T, float)
    P = PI2 * T ** 4 / 45 / HBARC ** 3
    return dict(P=P, eps=3 * P, s=4 * PI2 * T ** 3 / 45 / HBARC ** 3)


class Matter:
    def __init__(self, nuc, regime="npemu", YL=None, photons=True, jac="semi", YLmu=0.0):
        assert regime in ("npe", "npemu", "trapped", "trapped_mu")
        if regime in ("trapped", "trapped_mu"):
            assert YL is not None
        self.nuc = nuc; self.regime = regime; self.YL = YL; self.YLmu = YLmu; self.with_photons = photons
        self.k = 2 if regime in ("npemu", "trapped_mu") else 1
        self.jac = jac      # 'semi' (default, T>0): exact lepton/photon derivatives (jacobian_semi.py); 'fd': legacy
        self.name = f"{nuc.name}/{regime}" + (f"(YL={YL})" if YL is not None else "")

    # ------------------------------------------------------------------ state
    def state(self, n, T, Y):
        """n [fm^-3], T [MeV], Y array (..., k). Returns dict with P, eps, s (density), sbar (per baryon),
        dmu (..., k), and the chemical potentials."""
        n = np.asarray(n, float); T = np.asarray(T, float); Y = np.asarray(Y, float)
        Ye = Y[..., 0]
        Ymu = Y[..., 1] if self.regime in ("npemu", "trapped_mu") else np.zeros_like(Ye)
        Yp = Ye + Ymu
        nn, np_, T_ = np.broadcast_arrays(n * (1 - Yp), n * Yp, T)
        nb = self.nuc.nucleons(nn, np_, T_)
        cold = np.all(T_ == 0)
        ne = n * Ye
        mue = rfg_mu_from_n(ne, ME, T_)
        e = rfg(mue, ME, T_)
        P = nb["P"] + e["P"]; eps = nb["eps"] + e["eps"]; s = nb["s"] + e["s"]
        out = dict(mu_n=nb["mu_n"], mu_p=nb["mu_p"], mu_e=mue)
        if self.regime == "npemu":
            nmu = n * Ymu
            if cold:
                mumu = np.where(nmu > 0, rfg_mu_from_n(nmu, MMU, T_), MMU)
            else:
                mumu = rfg_mu_from_n(nmu, MMU, T_)
            m = rfg(mumu, MMU, T_)
            P = P + m["P"]; eps = eps + m["eps"]; s = s + m["s"]
            out["mu_mu"] = mumu
            dmu = np.stack([nb["mu_n"] - nb["mu_p"] - mue, nb["mu_n"] - nb["mu_p"] - mumu], axis=-1)
        elif self.regime == "trapped_mu":
            mumu = rfg_mu_from_n(n * Ymu, MMU, T_)
            m = rfg(mumu, MMU, T_)
            munue = massless_mu_from_n(n * (self.YL - Ye), T_); v1 = massless(munue, T_)
            munum = massless_mu_from_n(n * (self.YLmu - Ymu), T_); v2 = massless(munum, T_)
            for d_ in (m, v1, v2):
                P = P + d_["P"]; eps = eps + d_["eps"]; s = s + d_["s"]
            out.update(mu_mu=mumu, mu_nu=munue, mu_numu=munum)
            dmu = np.stack([nb["mu_n"] + munue - nb["mu_p"] - mue, nb["mu_n"] + munum - nb["mu_p"] - mumu], axis=-1)
        elif self.regime == "trapped":
            nnu = n * (self.YL - Ye)
            munu = massless_mu_from_n(nnu, T_)
            v = massless(munu, T_)
            P = P + v["P"]; eps = eps + v["eps"]; s = s + v["s"]
            out["mu_nu"] = munu
            dmu = (nb["mu_n"] + munu - nb["mu_p"] - mue)[..., None]
        else:
            dmu = (nb["mu_n"] - nb["mu_p"] - mue)[..., None]
        if self.with_photons and not cold:
            g = photons(T_)
            P = P + g["P"]; eps = eps + g["eps"]; s = s + g["s"]
        out.update(P=P, eps=eps, s=s, sbar=s / n, dmu=dmu, Yp=Yp)
        return out

    # ------------------------------------------------------------ equilibrium
    def _lepton_split(self, n, T, Yp):
        """npemu: given Y_p, find Y_mu with mu_mu = mu_e (pure lepton problem)."""
        nl = n * Yp
        def g(ym):
            mue = rfg_mu_from_n(nl - n * ym, ME, T); mum = rfg_mu_from_n(n * ym, MMU, T)
            return float(mue - mum)
        if T == 0:
            mue_all = float(rfg_mu_from_n(nl, ME, 0.0))
            if mue_all <= MMU:
                return 0.0
            return brentq(g, 0.0, Yp * (1 - 1e-13), xtol=1e-15, rtol=1e-14)
        lo = -1e-3 * Yp
        while g(lo) < 0:
            lo *= 10
        return brentq(g, lo, Yp * (1 - 1e-12), xtol=1e-16, rtol=1e-14)

    def _newton(self, n, z0, resid_rows, T_fixed=None, s0=None, tol=1e-13, maxit=60):
        """Vector Newton for beta equilibrium. z = Y (T fixed) or z = (T, Y) (s fixed)."""
        z = np.array(z0, float)
        m = len(z)
        for it in range(maxit):
            h = 1e-6 * np.maximum(np.abs(z), 1e-3)
            pts = np.repeat(z[None, :], 1 + 2 * m, axis=0)
            for j in range(m):
                pts[1 + 2 * j, j] += h[j]; pts[2 + 2 * j, j] -= h[j]
            if T_fixed is None:
                st = self.state(n, pts[:, 0], pts[:, 1:])
                R = np.column_stack([st["sbar"] - s0, st["dmu"]])
            else:
                st = self.state(n, T_fixed, pts)
                R = st["dmu"]
            r0 = R[0]
            Jm = np.column_stack([(R[1 + 2 * j] - R[2 + 2 * j]) / (2 * h[j]) for j in range(m)])
            dz = np.linalg.solve(Jm, r0)
            lam = 1.0
            # keep fractions/T in a sane range
            while lam > 1e-3:
                zn = z - lam * dz
                Yn = zn if T_fixed is not None else zn[1:]
                ok = np.all(Yn > -0.05) and np.all(Yn < 0.8)
                if T_fixed is None:
                    ok = ok and zn[0] > 0
                if ok:
                    break
                lam *= 0.5
            z = zn
            if np.all(np.abs(lam * dz) <= tol * np.maximum(np.abs(z), 1e-2)):
                return z
        raise RuntimeError(f"beta-equilibrium Newton did not converge at n={n}: z={z}, r={r0}")

    def _newton_bisect_1d(self, n, T, y0, lo=1e-5, hi=0.6, tol=1e-14, maxit=80):
        """Single channel: dmu(Y) is monotonically decreasing. Safeguarded Newton with a bracket, one
        vectorised state() call (y, y+h, y-h) per iteration."""
        f = lambda ys: self.state(n, T, np.asarray(ys, float)[:, None])["dmu"][:, 0]
        flo, fhi = f([lo, hi])
        if not (flo > 0 > fhi):
            raise ValueError(f"no beta-equilibrium bracket at n={n}, T={T}")
        y = min(max(y0, lo), hi)
        for _ in range(maxit):
            h = 1e-7 * max(y, 1e-3)
            fy, fp, fm = f([y, y + h, y - h])
            if fy > 0:
                lo = y
            else:
                hi = y
            d = (fp - fm) / (2 * h)
            yn = y - fy / d if d < 0 else 0.5 * (lo + hi)
            if not (lo < yn < hi):
                yn = 0.5 * (lo + hi)
            if abs(yn - y) <= tol * max(y, 1e-3):
                return np.array([yn])
            y = yn
        return np.array([y])

    def _guess_Y(self, n):
        if self.regime == "npemu":
            return np.array([0.06, 0.02])
        if self.regime == "trapped":
            return np.array([min(0.9 * self.YL, self.YL - 0.02) if self.YL > 0.05 else 0.5 * self.YL])
        if self.regime == "trapped_mu":
            return np.array([min(0.9 * self.YL, self.YL - 0.02) if self.YL > 0.05 else 0.5 * self.YL, 0.01])
        return np.array([0.06])

    def equilibrium_T(self, n, T, Y0=None):
        """Beta-equilibrium composition at fixed (n, T). Returns Y (k,)."""
        n = float(n); T = float(T)
        if T == 0 or (self.regime == "npemu" and Y0 is None):
            if self.regime == "npemu":
                def F(Yp):
                    ym = self._lepton_split(n, T, Yp)
                    return float(self.state(n, T, np.array([Yp - ym, ym]))["dmu"][0]), ym
                Yp = brentq(lambda y: F(y)[0], 1e-4, 0.5, xtol=1e-15, rtol=1e-13)
                ym = F(Yp)[1]
                return np.array([Yp - ym, ym])
            f = lambda y: float(self.state(n, T, np.array([y]))["dmu"][0])
            return np.array([brentq(f, 1e-5, 0.5, xtol=1e-15, rtol=1e-13)])
        z0 = self._guess_Y(n) if Y0 is None else np.array(Y0, float)
        if self.k == 1:
            return self._newton_bisect_1d(n, T, float(z0[0]))
        try:
            return self._newton(n, z0, None, T_fixed=T)
        except (RuntimeError, np.linalg.LinAlgError):
            if self.k == 1:
                f = lambda y: float(self.state(n, T, np.array([y]))["dmu"][0])
                return np.array([brentq(f, 1e-5, 0.6, xtol=1e-15, rtol=1e-13)])
            if self.regime == "trapped_mu":
                return self._nested_trapped_mu(n, T)
            return self.equilibrium_T(n, T, Y0=None)     # robust nested solve

    def _nested_trapped_mu(self, n, T):
        """Robust fallback for 'trapped_mu': for each Y_mu solve dmu_e(Y_e) = 0 by bracketing (monotone in
        Y_e), then bracket dmu_mu(Y_mu) = 0 (monotone decreasing in Y_mu)."""
        def ye_of(ym):
            f = lambda ye: float(self.state(n, T, np.array([ye, ym]))["dmu"][0])
            return brentq(f, 1e-6, self.YL + 0.3, xtol=1e-15, rtol=1e-14)
        g = lambda ym: float(self.state(n, T, np.array([ye_of(ym), ym]))["dmu"][1])
        lo, hi = 1e-9, 0.2
        while g(hi) > 0 and hi < 0.6:
            hi *= 1.5
        ym = brentq(g, lo, hi, xtol=1e-16, rtol=1e-14)
        return np.array([ye_of(ym), ym])

    def equilibrium_s(self, n, sbar, T_guess=10.0, Y0=None):
        """Beta equilibrium at fixed entropy per baryon: returns (T, Y)."""
        Y0 = self.equilibrium_T(n, T_guess) if Y0 is None else Y0
        z = self._newton(float(n), np.concatenate([[T_guess], Y0]), None, T_fixed=None, s0=sbar)
        return z[0], z[1:]

    # ------------------------------------------------------------- Jacobian
    def jacobian(self, n, T, Y, rel=2e-3, ymin=2e-3):
        """J[i, j]: rows (P, sbar, dmu_1..k), cols (n, T, Y_1..k); 4th-order central differences.
        For T = 0 the T column is not computed (zeros)."""
        k = self.k
        x0 = np.concatenate([[n, T], Y])
        steps = np.empty(2 + k)
        steps[0] = rel * n; steps[1] = rel * T
        steps[2:] = rel * np.maximum(np.abs(Y), ymin)
        cols = [0] + ([1] if T > 0 else []) + list(range(2, 2 + k))
        pts = []
        for j in cols:
            for c in (-2, -1, 1, 2):
                x = x0.copy(); x[j] += c * steps[j]; pts.append(x)
        pts = np.array(pts)
        st = self.state(pts[:, 0], pts[:, 1], pts[:, 2:])
        F = np.column_stack([st["P"], st["sbar"], st["dmu"]])
        Jm = np.zeros((2 + k, 2 + k))
        for i, j in enumerate(cols):
            f = F[4 * i:4 * i + 4]
            Jm[:, j] = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * steps[j])
        return Jm

    @staticmethod
    def _schur(Jm, n, cons, free):
        """n [P_n - P_q g_q^{-1} g_n] for constraint rows `cons` and free columns `free`."""
        if not cons:
            return n * Jm[0, 0], 0.0
        gq = Jm[np.ix_(cons, free)]; gn = Jm[cons, 0]; Pq = Jm[0, free]
        corr = n * Pq @ np.linalg.solve(gq, gn)
        return n * Jm[0, 0] - corr, corr

    def moduli(self, n, T, Y=None, rel=2e-3, channels=None):
        """All moduli at background (n, T, Y). If Y is None, beta equilibrium at (n, T) is used.
        `channels`: list of active channel indices (default: all; at T=0 the muon channel is dropped
        below the muon threshold)."""
        if Y is None:
            Y = self.equilibrium_T(n, T)
        k = self.k
        if channels is None:
            channels = list(range(k))
            if self.regime == "npemu" and T == 0 and Y[1] <= 0:
                channels = [0]
        Jm = self._jac(n, T, Y, rel)
        st = self.state(n, T, Y)
        return self._post(n, T, Y, Jm, st, channels)

    def _jac(self, n, T, Y, rel=2e-3):
        if T > 0 and self.jac == "semi":
            from .jacobian_semi import jacobian_semi
            return jacobian_semi(self, n, T, np.atleast_1d(Y)[None, :], rel=rel)[0]
        return self.jacobian(n, T, Y, rel=rel)

    def _post(self, n, T, Y, Jm, st, channels):
        k = self.k
        hot = T > 0
        S, Tc = ([1], [1]) if hot else ([], [])
        dmu_rows = [2 + i for i in channels]; Ycols = [2 + i for i in channels]
        MU, cU = self._schur(Jm, n, S, Tc)
        MR, cR = self._schur(Jm, n, S + dmu_rows, Tc + Ycols)
        MUT, cUT = self._schur(Jm, n, [], [])
        MRT, cRT = self._schur(Jm, n, dmu_rows, Ycols)
        out = dict(n=n, T=T, Y=np.array(Y), P=float(st["P"]), eps=float(st["eps"]), sbar=float(st["sbar"]),
                   Yp=float(st["Yp"]), M_U=MU, M_R=MR, dM=cR - cU, M_U_T=MUT, M_R_T=MRT, dM_T=cRT - cUT)
        if self.regime in ("trapped", "trapped_mu"):
            out["Ynu"] = self.YL - float(Y[0])
        if self.regime in ("npemu", "trapped_mu"):
            out["Ymu"] = float(Y[1])
        # per-channel decomposition (only one channel relaxes, the other frozen)
        for i in range(k):
            if i in channels:
                MRi, cRi = self._schur(Jm, n, S + [2 + i], Tc + [2 + i])
                out[f"dM_ch{i}"] = cRi - cU
            else:
                out[f"dM_ch{i}"] = 0.0
        # Harris A, B (isentropic: derivatives at fixed s/n, i.e. eliminate T)
        A = np.zeros(k); Bm = np.zeros((k, k))
        for i in range(k):
            dn = Jm[2 + i, 0]; dY = Jm[2 + i, 2:2 + k].copy()
            if hot:
                dn = dn - Jm[2 + i, 1] * Jm[1, 0] / Jm[1, 1]
                dY = dY - Jm[2 + i, 1] * Jm[1, 2:2 + k] / Jm[1, 1]
            A[i] = n * dn; Bm[i] = dY / n
        out["A"] = A; out["B"] = Bm
        out["A_T"] = np.array([n * Jm[2 + i, 0] for i in range(k)])           # isothermal A
        ch = channels
        if ch:
            Ab = A[ch]; Bb = Bm[np.ix_(ch, ch)]
            out["dM_AB"] = float(-Ab @ np.linalg.solve(Bb, Ab))     # = A^T |B|^{-1} A
        else:
            out["dM_AB"] = 0.0
        out["cU2"] = MU / (out["eps"] + out["P"]); out["cR2"] = MR / (out["eps"] + out["P"])
        out["Qmin"] = 2 * np.sqrt(MR * MU) / out["dM"] if out["dM"] > 0 else np.inf
        out["channels"] = ch
        return out

    # ------------------------------------------------------- batched (fast)
    def equilibrium_T_vec(self, n, T, Y0=None, tol=1e-13, maxit=60):
        """Batched Newton for beta equilibrium at fixed (n_i, T_i), T > 0. Returns Y (N, k)."""
        n = np.atleast_1d(np.asarray(n, float)); T = np.broadcast_to(np.asarray(T, float), n.shape).copy()
        assert np.all(T > 0)
        N = len(n); m = self.k
        z = np.tile(self._guess_Y(n[0]), (N, 1)) if Y0 is None else np.array(Y0, float).reshape(N, m)
        for it in range(maxit):
            h = 1e-6 * np.maximum(np.abs(z), 1e-3)
            pts = np.repeat(z[:, None, :], 1 + 2 * m, axis=1)
            for j in range(m):
                pts[:, 1 + 2 * j, j] += h[:, j]; pts[:, 2 + 2 * j, j] -= h[:, j]
            st = self.state(n[:, None], T[:, None], pts)
            R = st["dmu"]                                 # (N, 1+2m, m)
            r0 = R[:, 0, :]
            Jm = np.stack([(R[:, 1 + 2 * j, :] - R[:, 2 + 2 * j, :]) / (2 * h[:, j:j + 1]) for j in range(m)],
                          axis=-1)                         # (N, m, m)
            dz = np.linalg.solve(Jm, r0[..., None])[..., 0]
            lam = np.ones(N)
            for _ in range(12):
                zn = z - lam[:, None] * dz
                bad = np.any(zn < -0.05, axis=1) | np.any(zn > 0.8, axis=1)
                if not bad.any():
                    break
                lam = np.where(bad, 0.5 * lam, lam)
            z = zn
            if np.all(np.abs(lam[:, None] * dz) <= tol * np.maximum(np.abs(z), 1e-2)):
                return z
        raise RuntimeError("batched beta-equilibrium Newton did not converge")

    def jacobian_vec(self, n, T, Y, rel=2e-3, ymin=2e-3):
        """Batched version of `jacobian` (T > 0 for all points). Returns (N, 2+k, 2+k)."""
        n = np.atleast_1d(n); N = len(n); k = self.k
        T = np.broadcast_to(np.asarray(T, float), n.shape)
        x0 = np.column_stack([n, T, Y])                    # (N, 2+k)
        steps = np.column_stack([rel * n, rel * T, rel * np.maximum(np.abs(Y), ymin)])
        cols = list(range(2 + k))
        pts = np.repeat(x0[:, None, :], 4 * len(cols), axis=1)
        for i, j in enumerate(cols):
            for c_i, c in enumerate((-2, -1, 1, 2)):
                pts[:, 4 * i + c_i, j] += c * steps[:, j]
        st = self.state(pts[..., 0], pts[..., 1], pts[..., 2:])
        F = np.concatenate([st["P"][..., None], st["sbar"][..., None], st["dmu"]], axis=-1)  # (N, 4c, 2+k)
        Jm = np.zeros((N, 2 + k, 2 + k))
        for i, j in enumerate(cols):
            f = F[:, 4 * i:4 * i + 4, :]
            Jm[:, :, j] = (f[:, 0] - 8 * f[:, 1] + 8 * f[:, 2] - f[:, 3]) / (12 * steps[:, j:j + 1])
        return Jm

    def moduli_grid(self, n, T, Y0=None, rel=2e-3):
        """Moduli on a density grid at fixed T (T > 0: batched; T = 0: point by point).
        Returns list of dicts (same keys as `moduli`)."""
        n = np.atleast_1d(np.asarray(n, float))
        if np.all(np.asarray(T) == 0):
            return [self.moduli(float(x), 0.0, rel=rel) for x in n]
        Tn = np.broadcast_to(np.asarray(T, float), n.shape)
        Y = self.equilibrium_T_vec(n, Tn, Y0)
        if self.jac == "semi":
            from .jacobian_semi import jacobian_semi
            Jm = jacobian_semi(self, n, Tn, Y, rel=rel)
        else:
            Jm = self.jacobian_vec(n, Tn, Y, rel=rel)
        st = self.state(n, Tn, Y)
        out = []
        for i in range(len(n)):
            sti = {key: (v[i] if np.ndim(v) > 0 else v) for key, v in st.items()}
            out.append(self._post(float(n[i]), float(Tn[i]), Y[i], Jm[i], sti, list(range(self.k))))
        return out

    # ----------------------------------------------- independent path check
    def moduli_path(self, n, T, h=2e-4, order=4):
        """M_U, M_R by differentiating P along explicitly solved paths (isentropic: total s/n fixed, incl.
        nu_e in trapped matter; frozen path at fixed Y, equilibrium path with dmu = 0), order 4 or 6."""
        Y0 = self.equilibrium_T(n, T)
        s0 = float(self.state(n, T, Y0)["sbar"]) if T > 0 else 0.0
        cs, ws = ((-2, -1, 1, 2), np.array([1, -8, 8, -1]) / 12.0) if order == 4 else             ((-3, -2, -1, 1, 2, 3), np.array([-1, 9, -45, 45, -9, 1]) / 60.0)
        PU, PR = [], []
        for c in cs:
            nn = n * (1 + c * h)
            if T > 0:
                TU = brentq(lambda t: float(self.state(nn, t, Y0)["sbar"]) - s0, 0.5 * T, 2 * T, xtol=1e-14,
                            rtol=1e-15)
                PU.append(float(self.state(nn, TU, Y0)["P"]))
                TR, YR = self.equilibrium_s(nn, s0, T, Y0=Y0)
                PR.append(float(self.state(nn, TR, YR)["P"]))
            else:
                PU.append(float(self.state(nn, 0.0, Y0)["P"]))
                PR.append(float(self.state(nn, 0.0, self.equilibrium_T(nn, 0.0))["P"]))
        d = lambda f: float(np.dot(ws, f) / h)
        return dict(M_U=d(PU), M_R=d(PR))
