"""relaxation strength Delta M / M_R = c_fr^2/c_eq^2 - 1 in exotic matter (T = 0), own
illustrative calculations with standard textbook models (NOT a survey of published numbers; the literature values
are given in the paper).

(a) Hyperonic matter: NL3 nucleons + Lambda hyperons (no Sigma, Xi), SU(6) x_omega = 2/3, x_sigma fixed by
    U_Lambda(n0) = -28 MeV, x_rho = 0; electrons + muons.  Two relaxed moduli:
      M_R^s   : strangeness equilibrium only (mu_n = mu_Lambda), Y_p, Y_e, Y_mu frozen
                (non-leptonic channel; the c_eq of Ghosh et al. 2026, arXiv:2608.07311, Eq. 21)
      M_R^all : full beta + strangeness equilibrium.
    M_U: all fractions frozen.
(b) Unpaired quark matter: free u, d (massless), s (m_s = 100, 150 MeV), electrons; bag constant cancels in
    n dP/dn. Non-leptonic d + u <-> s + u (Y_u, Y_e frozen, mu_d = mu_s) and full equilibrium.
(c) Gibbs hadron-quark mixed phase (Glendenning): NL3 npe + MIT bag (m_s = 100 MeV, B^(1/4) scanned),
    global charge neutrality, no muons. Equilibrium modulus M_R = n^2 dmu_n/dn along the Gibbs path; frozen
    modulus: Wood/Reuss mixture (no phase conversion, each phase compressed at fixed composition, pressure
    balance kept, electrons uniform): M_U = [(1-chi)/K_h + chi/K_q]^-1 + K_e  (cf. Jaikumar et al. 2021,
    arXiv:2101.06349, Eq. 75 for the analogous sound-speed rule).

    PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev3_exotic
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from .constants import HBARC, ME, MMU
from .fermi import rfg, rfg_mu_from_n
from .rmf import NLRMF, H3
from ..provenance import save_csv

M_LAM = 1115.683
X_W = 2.0 / 3.0
U_LAM = -28.0
QTH = 4.83   # Delta M / M_R above which local Q_min < 1  (2 sqrt(1+r)/r = 1  ->  r = 2 + 2 sqrt 2)


# --------------------------------------------------------------------------- (a) hyperons
class NL3Lambda:
    def __init__(self):
        self.b = NLRMF("NL3")
        n0 = 0.1482
        r = self.b.nucleons(n0 / 2, n0 / 2, 0.0)
        self.xs = float((X_W * r["W"] - U_LAM) / r["Phi"])

    def fields(self, nn, np_, nl):
        b = self.b
        W, R = b.vector_fields(np.asarray(nn + X_W * nl / 2), np.asarray(np_ + X_W * nl / 2))
        W, R = float(W), float(R)

        def ns(phi):
            s = 0.0
            for nq, m in ((nn, b.M - phi), (np_, b.M - phi), (nl, M_LAM - self.xs * phi)):
                s += float(rfg(rfg_mu_from_n(nq, m, 0.0, 2.0), m, 0.0, 2.0)["ns"]) * (1 if nq is not nl else self.xs)
            return s

        f = lambda phi: b.Cs * phi + b.kappa / 2 * phi ** 2 + b.lam / 6 * phi ** 3 - ns(phi) * H3
        phi = brentq(f, 1e-6, 0.999 * b.M, xtol=1e-12)
        return phi, W, R

    def state(self, n, Yp, Yl, Ye, Ymu):
        b = self.b
        nn, np_, nl = n * (1 - Yp - Yl), n * Yp, n * Yl
        phi, W, R = self.fields(nn, np_, nl)
        P, mus = 0.0, {}
        for k, nq, m in (("n", nn, b.M - phi), ("p", np_, b.M - phi), ("L", nl, M_LAM - self.xs * phi)):
            nu = float(rfg_mu_from_n(nq, m, 0.0, 2.0)); P += float(rfg(nu, m, 0.0, 2.0)["P"]); mus[k] = nu
        mus["n"] += W - R / 2; mus["p"] += W + R / 2; mus["L"] += X_W * W
        P += (-b.Cs * phi ** 2 / 2 - b.kappa * phi ** 3 / 6 - b.lam * phi ** 4 / 24 + b.Cv * W ** 2 / 2
              + b.zeta * W ** 4 / 24 + b.Cr * R ** 2 / 2 + b.Lv * W ** 2 * R ** 2) / H3
        for k, Y, m in (("e", Ye, ME), ("mu", Ymu, MMU)):
            mu = float(rfg_mu_from_n(n * Y, m, 0.0, 2.0)); P += float(rfg(mu, m, 0.0, 2.0)["P"]); mus[k] = mu
        return P, mus

    def leptons(self, n, Yp):
        """split charge n*Yp into e and mu with mu_e = mu_mu."""
        ne = lambda mu: float(rfg(mu, ME, 0.0, 2.0)["n"] + rfg(mu, MMU, 0.0, 2.0)["n"]) - n * Yp
        mu = brentq(ne, ME * 1.0000001, 2000.0, xtol=1e-12)
        Ye = float(rfg(mu, ME, 0.0, 2.0)["n"]) / n
        return Ye, Yp - Ye

    def beta(self, n, Yl):
        def g(Yp):
            Ye, Ym = self.leptons(n, Yp)
            _, m = self.state(n, Yp, Yl, Ye, Ym)
            return m["n"] - m["p"] - m["e"]
        Yp = brentq(g, 1e-4, 0.5 * (1 - Yl), xtol=1e-12)
        return (Yp,) + self.leptons(n, Yp)

    def full_eq(self, n):
        def h(Yl):
            Yp, Ye, Ym = self.beta(n, Yl)
            _, m = self.state(n, Yp, Yl, Ye, Ym)
            return m["n"] - m["L"]
        Yl = 0.0 if h(0.0) <= 0 else brentq(h, 0.0, 0.6, xtol=1e-12)
        return (Yl,) + self.beta(n, Yl)

    def strange_eq(self, n, Yp, Ye, Ym):
        h = lambda Yl: (lambda m: m["n"] - m["L"])(self.state(n, Yp, Yl, Ye, Ym)[1])
        return 0.0 if h(0.0) <= 0 else brentq(h, 0.0, min(0.95 - Yp, 0.75), xtol=1e-12)

    def moduli(self, n, rel=2e-4):
        Yl, Yp, Ye, Ym = self.full_eq(n)
        h = rel * n
        P = lambda nn_, *Y: self.state(nn_, *Y)[0]
        MU = n * (P(n + h, Yp, Yl, Ye, Ym) - P(n - h, Yp, Yl, Ye, Ym)) / (2 * h)
        Ps = [P(x, Yp, self.strange_eq(x, Yp, Ye, Ym), Ye, Ym) for x in (n + h, n - h)]
        MRs = n * (Ps[0] - Ps[1]) / (2 * h)
        Pa = []
        for x in (n + h, n - h):
            l_, p_, e_, m_ = self.full_eq(x); Pa.append(P(x, p_, l_, e_, m_))
        MRa = n * (Pa[0] - Pa[1]) / (2 * h)
        return dict(n=n, YL=Yl, Yp=Yp, Ye=Ye, Ymu=Ym, M_U=MU, M_R_s=MRs, M_R_all=MRa,
                    dM_over_MR_s=(MU - MRs) / MRs, dM_over_MR_all=(MU - MRa) / MRa)


def run_hyperons():
    m = NL3Lambda()
    print("NL3+Lambda: x_sigma =", m.xs)
    rows = []
    for n in np.round(np.concatenate([np.arange(0.20, 0.30, 0.02), np.arange(0.285, 0.31, 0.0025),
                                      np.arange(0.32, 0.81, 0.02)]), 4):
        try:
            o = m.moduli(float(n))
        except ValueError as ex:          # mean-field root not bracketed (very high Y_Lambda); stop the scan
            print("stop at n =", n, ex); break
        o["x_sigma"] = m.xs; rows.append(o)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items()})
    save_csv("eos_rev3_exotic_hyperons.csv", rows, __file__,
             dict(model="NL3 + Lambda (SU6 x_w=2/3, U_L=-28 MeV), npe mu Lambda, T=0", x_sigma=m.xs))
    return rows


# --------------------------------------------------------------------------- (b) quark matter
def quark_P(mus, ms):
    """mus: (mu_u, mu_d, mu_s, mu_e) -> P (without bag), densities."""
    out = [rfg(mus[0], 0.0, 0.0, 6.0), rfg(mus[1], 0.0, 0.0, 6.0), rfg(mus[2], ms, 0.0, 6.0),
           rfg(mus[3], ME, 0.0, 2.0)]
    return sum(float(o["P"]) for o in out), [float(o["n"]) for o in out]


def quark_P_from_n(nu, nd, ns, ne, ms):
    mu = [float(rfg_mu_from_n(nu, 0.0, 0.0, 6.0)), float(rfg_mu_from_n(nd, 0.0, 0.0, 6.0)),
          float(rfg_mu_from_n(ns, ms, 0.0, 6.0)), float(rfg_mu_from_n(ne, ME, 0.0, 2.0))]
    return quark_P(mu, ms)[0], mu


def quark_eq_mu(mu, ms):
    """beta-equilibrated neutral quark matter at mu_d = mu_s = mu: returns mu_e."""
    def q(me):
        _, n = quark_P((mu - me, mu, mu, me), ms)
        return 2 * n[0] - n[1] - n[2] - 3 * n[3]
    return brentq(q, 0.0, 0.5 * mu, xtol=1e-12)


def run_quarks():
    rows = []
    for ms in (100.0, 150.0):
        for nB in (0.3, 0.5, 0.8, 1.2):
            mu = brentq(lambda m_: (lambda n: (n[0] + n[1] + n[2]) / 3)(quark_P((m_ - quark_eq_mu(m_, ms), m_, m_,
                                                                                    quark_eq_mu(m_, ms)), ms)[1]) - nB,
                        150.0, 1500.0, xtol=1e-10)
            me = quark_eq_mu(mu, ms)
            _, n = quark_P((mu - me, mu, mu, me), ms)
            Y = np.array(n) / nB
            h = 2e-4 * nB
            PU = [quark_P_from_n(*(Y * x), ms)[0] for x in (nB + h, nB - h)]
            MU = nB * (PU[0] - PU[1]) / (2 * h)

            def P_nonlep(x):        # Y_u, Y_e fixed; d+s = 3x - u ; mu_d = mu_s
                nu_, ne_ = Y[0] * x, Y[3] * x
                tot = 3 * x - nu_
                f = lambda nd: (lambda m: m[1] - m[2])(quark_P_from_n(nu_, nd, tot - nd, ne_, ms)[1])
                nd = brentq(f, 1e-9 * tot, tot * (1 - 1e-9), xtol=1e-14)
                return quark_P_from_n(nu_, nd, tot - nd, ne_, ms)[0]
            MRnl = nB * (P_nonlep(nB + h) - P_nonlep(nB - h)) / (2 * h)

            def P_full(x):
                m_ = brentq(lambda mm: (lambda nn: (nn[0] + nn[1] + nn[2]) / 3)(
                    quark_P((mm - quark_eq_mu(mm, ms), mm, mm, quark_eq_mu(mm, ms)), ms)[1]) - x, 150.0, 1500.0,
                    xtol=1e-13)
                e_ = quark_eq_mu(m_, ms)
                return quark_P((m_ - e_, m_, m_, e_), ms)[0]
            MRa = nB * (P_full(nB + h) - P_full(nB - h)) / (2 * h)
            r = dict(m_s=ms, n=nB, mu_q=mu, Y_s=Y[2] / 3, Y_e=Y[3], M_U=MU, M_R_nonlep=MRnl, M_R_all=MRa,
                     dM_over_MR_nonlep=(MU - MRnl) / MRnl, dM_over_MR_all=(MU - MRa) / MRa,
                     ms4_over_mu4=(ms / mu) ** 4)
            rows.append(r); print(r)
    save_csv("eos_rev3_exotic_quarks.csv", rows, __file__, dict(model="free u,d,s quarks + e (MIT bag, B cancels)"))
    return rows


# --------------------------------------------------------------------------- (c) Gibbs mixed phase
class Gibbs:
    def __init__(self, B14, ms=100.0):
        self.h = NLRMF("NL3"); self.B = B14 ** 4 / HBARC ** 3; self.ms = ms; self.B14 = B14
        self._g = (0.2, 0.05)

    def _grid(self):
        if not hasattr(self, "_G"):
            n = np.linspace(0.05, 2.0, 400); y = np.linspace(0.0005, 0.5, 200)
            N, Y = np.meshgrid(n, y, indexing="ij")
            r = self.h.nucleons(N * (1 - Y), N * Y, 0.0)
            self._G = (N, Y, np.asarray(r["mu_n"]), np.asarray(r["mu_p"]))
        return self._G

    def hadron(self, mun, mue):
        """nn, np with mu_n, mu_p = mu_n - mu_e: grid start + 2D Newton in (n, Y_p)."""
        from scipy.optimize import fsolve
        N, Y, MN, MP = self._grid()
        k = np.unravel_index(np.argmin((MN - mun) ** 2 + (MP - mun + mue) ** 2), N.shape)
        def f(x):
            n, y = x
            r = self.h.nucleons(n * (1 - y), n * y, 0.0)
            return [float(r["mu_n"]) - mun, float(r["mu_p"]) - (mun - mue)]
        x, info, ier, _ = fsolve(f, [N[k], Y[k]], full_output=True, xtol=1e-13)
        if ier != 1 or not (0 < x[1] < 1) or np.max(np.abs(f(x))) > 1e-6:
            raise ValueError("hadron solve failed")
        nn, np_ = x[0] * (1 - x[1]), x[0] * x[1]
        r = self.h.nucleons(nn, np_, 0.0)
        return nn, np_, float(r["P"])

    def quark(self, mun, mue):
        mud = (mun + mue) / 3; muu = (mun - 2 * mue) / 3
        P, n = quark_P((muu, mud, mud, 0.0), self.ms)
        return P - self.B, n[:3]

    def point(self, mun):
        def dp(mue):
            return self.hadron(mun, mue)[2] - self.quark(mun, mue)[0]
        grid, vals = [], []
        for m in np.arange(2.0, 302.0, 6.0):
            try:
                vals.append(dp(m)); grid.append(m)
            except ValueError:
                pass
        roots = []
        for i in range(len(grid) - 1):
            if vals[i] * vals[i + 1] < 0 and grid[i + 1] - grid[i] < 6.5:
                roots.append(brentq(dp, grid[i], grid[i + 1], xtol=1e-11))
        if not roots:
            raise ValueError("no Gibbs pressure balance")
        mue = roots[0]
        nn, np_, Ph = self.hadron(mun, mue)
        Pq, (nu, nd, ns) = self.quark(mun, mue)
        ne = float(rfg(mue, ME, 0.0, 2.0)["n"])
        qh, qq = np_, (2 * nu - nd - ns) / 3
        chi = (ne - qh) / (qq - qh)
        nh, nq = nn + np_, (nu + nd + ns) / 3
        nB = (1 - chi) * nh + chi * nq
        return dict(mun=mun, mue=mue, chi=chi, nB=nB, nn=nn, np=np_, nu=nu, nd=nd, ns=ns, ne=ne, nh=nh, nq=nq,
                    P=Ph + float(rfg(mue, ME, 0.0, 2.0)["P"]))

    def moduli(self, mun, dmu=0.05):
        o = self.point(mun)
        if not (0 < o["chi"] < 1):
            return o
        nB = o["nB"]
        dn = (self.point(mun + dmu)["nB"] - self.point(mun - dmu)["nB"]) / (2 * dmu)
        MR = nB ** 2 / dn
        e = 2e-4
        # hadron phase, frozen Y_p
        Pf = lambda s: float(self.h.nucleons(o["nn"] * s, o["np"] * s, 0.0)["P"])
        Kh = (Pf(1 + e) - Pf(1 - e)) / (2 * e)
        Pq = lambda s: quark_P_from_n(o["nu"] * s, o["nd"] * s, o["ns"] * s, 0.0, self.ms)[0]
        Kq = (Pq(1 + e) - Pq(1 - e)) / (2 * e)
        Pe = lambda s: float(rfg(rfg_mu_from_n(o["ne"] * s, ME, 0.0, 2.0), ME, 0.0, 2.0)["P"])
        Ke = (Pe(1 + e) - Pe(1 - e)) / (2 * e)
        MU = 1.0 / ((1 - o["chi"]) / Kh + o["chi"] / Kq) + Ke
        o.update(M_R=MR, M_U=MU, K_h=Kh, K_q=Kq, K_e=Ke, dM_over_MR=(MU - MR) / MR, B14=self.B14, m_s=self.ms)
        return o


def run_gibbs():
    rows = []
    for B14 in (180.0, 190.0, 200.0):
        g = Gibbs(B14)
        found = False
        for mun in np.arange(1000.0, 1400.0, 8.0):
            try:
                o = g.moduli(float(mun))
            except Exception as ex:          # outside bracket: no mixed phase at this mu_n
                continue
            if "M_R" in o:
                found = True
                rows.append(o)
                print(f"B14={B14} mun={mun:.0f} nB={o['nB']:.3f} chi={o['chi']:.3f} MR={o['M_R']:.1f} "
                      f"MU={o['M_U']:.1f} dM/MR={o['dM_over_MR']:.3f}")
            elif found:
                break
    save_csv("eos_rev3_exotic_gibbs.csv", rows, __file__,
             dict(model="NL3 npe + MIT bag (m_s=100 MeV), Gibbs, global neutrality, Wood frozen modulus"))
    return rows


def main():
    run_quarks()
    run_hyperons()
    run_gibbs()


if __name__ == "__main__":
    import sys
    {"q": run_quarks, "y": run_hyperons, "g": run_gibbs}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
