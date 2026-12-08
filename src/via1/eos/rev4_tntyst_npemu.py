"""relaxation strength of TNTYST with muons (npe mu), cold matter.

Table: CompOSE eos/107, "TNTYST(KOST2) variational EoS at zero temperature (with electrons)" (see
rev3_tntyst_table.py for download/sha256).  Its data sheet (eos.pdf, T0 folder) states that "contributions of
electrons and photons have been added"; the table has n, p, alpha, one average heavy nucleus, electrons; no muons.

STEP 1 -- baryon-only table (subtraction of the electron gas, verified):
  CompOSE: mu_n = mu_b, mu_p = mu_b + mu_q, mu_e = mu_l - mu_q.  At every node with 0.12 <= n_B <= 0.6 fm^-3 the
  tabulated mu_e equals the ideal T = 0 relativistic Fermi-gas value at n_e = Y_q n_B to a CONSTANT relative offset
  1.53e-5, which is exactly (197.33/197.3269804 - 1): the table uses hbar c = 197.33 MeV fm (inferred; see
  `check_electrons`).  The Euler relation P + e = n_B[(1-Y_q)mu_n + Y_q mu_p] + n_e mu_e closes to <= 2e-4 MeV fm^-3.
  At T = 0 there are no positrons and no photons, so the electron part is fully fixed by mu_e and
      P_b = P - P_e^ideal(n_e; hbar c = 197.33),   e_b = e - e_e^ideal,   mu_n, mu_p from (mu_b, mu_q)
  is the exact baryon-only (hadronic) equation of state of the table.  Uniform matter (no nucleus in eos.compo)
  holds for n_B >= 0.0954 fm^-3 (grid index 92) at Y_q = 0.01-0.10.

STEP 2 -- npe mu matter: the via1 `Matter` class with regime 'npemu' (ideal relativistic e-, mu-, charge
neutrality Y_p = Y_e + Y_mu, neutrino-transparent beta equilibrium mu_n - mu_p = mu_e = mu_mu).
Frozen composition: BOTH Y_e and Y_mu fixed (equivalently x_p = Y_p and x_mu), i.e. neither the Urca channels
nor the lepton-conversion processes act during an oscillation; the relaxed modulus lets both Urca channels
equilibrate (Schur complement over both delta mu rows) -> Delta M = a^T G^{-1} a (thmA.tex, Eq. for multichannel
Delta M), cross-checked with the Harris form A^T |B|^{-1} A and per-channel values.

STEP 3 -- error budget (table interpolation): variants of
  spline order (ndimage B-spline 3 and 5; scipy RectBivariateSpline k=3), FD step rel in {0.002, 0.01, 0.05, 0.1},
  density window (all nodes n >= 0.005 incl. non-uniform matter, or uniform matter only n >= 0.0954),
  grid subsampling (every 2nd Y_q node; every 2nd n_B node, two phases).
Conservative bound at each density = max over variants of max(|dM_schur|, |dM_AB|).

    VIA1_TNTYST_DIR=<dir> PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev4_tntyst_npemu
Output: results/eos_rev4_micro_tntyst_npemu.csv, results/eos_rev4_micro_tntyst_npemu_summary.json
"""
from __future__ import annotations
import os
import numpy as np
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq
from .matter import Matter
from .rev3_tntyst_table import load_table_T0
from .constants import ME, PI2, dM_from_zeta_cgs
from ..provenance import save_csv, save_json

BASE = os.environ.get("VIA1_TNTYST_DIR", "")
HBARC_TABLE = 197.33          # inferred from the constant 1.53e-5 offset of the tabulated mu_e (see check_electrons)
NSATS = (0.15, 0.16)
X = (1.0, 1.5, 2.0, 2.5, 3.0)
CR = {"low": 0.4e30, "medium": 1.0e30, "high": 2.4e30}
N_UNIFORM = 0.0954            # first uniform-matter node (eos.compo: no heavy nucleus for n_B >= 0.09544 fm^-3)


def electrons_T0(ne, hbarc=HBARC_TABLE, m=ME):
    """Ideal relativistic electron gas at T = 0 (g = 2): mu, P, e (incl. rest mass) [MeV, MeV fm^-3]."""
    ne = np.asarray(ne, float)
    kf = (3 * PI2 * ne) ** (1 / 3) * hbarc
    mu = np.sqrt(kf ** 2 + m ** 2)
    t = kf / m
    asinh = np.arcsinh(t)
    pref = m ** 4 / (8 * PI2 * hbarc ** 3)
    # closed forms (g = 2): e = m^4/(8 pi^2)[t(2t^2+1)sqrt(1+t^2) - asinh t],
    #                       P = m^4/(24 pi^2)[t(2t^2-3)sqrt(1+t^2) + 3 asinh t]   (units: / (hbar c)^3)
    e =pref * (t * (2 * t ** 2 + 1) * np.sqrt(1 + t ** 2) - asinh)
    P = pref / 3 * (t * (2 * t ** 2 - 3) * np.sqrt(1 + t ** 2) + 3 * asinh)
    return dict(mu=mu, P=P, e=e)


def baryon_nodes(base=None):
    """Baryon-only quantities on the table nodes (T = 0)."""
    t = load_table_T0(base or BASE)
    mn = float(t["mn"]); nb = t["nb"]; yq = t["yq"]
    n2 = nb[:, None]; Y2 = yq[None, :]
    P = t["p_nb"][0] * n2
    e = (t["e"][0] + 1) * mn * n2
    el = electrons_T0(n2 * Y2)
    mun = (t["mub"][0] + 1) * mn
    mup = mun + t["muq"][0] * mn
    mue_tab = (t["mul"][0] - t["muq"][0]) * mn
    return dict(nb=nb, yq=yq, mn=mn, Pb=P - el["P"], eb=e - el["e"], mun=mun, mup=mup, dhad=mun - mup,
                mue_tab=mue_tab, mue_ideal=el["mu"], P=P, e=e, Pe=el["P"], ee=el["e"])


def check_electrons(base=None, nlo=0.12, nhi=0.6):
    """Verification of the subtraction: mu_e(table)/mu_e(ideal, hbar c=197.33) - 1 and the Euler residual."""
    d = baryon_nodes(base)
    i = (d["nb"] >= nlo) & (d["nb"] <= nhi)
    n2 = d["nb"][i][:, None]; Y2 = d["yq"][None, :]
    rel = d["mue_tab"][i] / d["mue_ideal"][i] - 1
    from .constants import HBARC
    rel_repo = d["mue_tab"][i] / electrons_T0(n2 * Y2, hbarc=HBARC)["mu"] - 1
    euler = n2 * ((1 - Y2) * d["mun"][i] + Y2 * d["mup"][i]) + n2 * Y2 * d["mue_tab"][i] - d["P"][i] - d["e"][i]
    eul_b = n2 * ((1 - Y2) * d["mun"][i] + Y2 * d["mup"][i]) - d["Pb"][i] - d["eb"][i]
    return dict(mue_rel_max=float(np.nanmax(np.abs(rel))), mue_rel_repo_hbarc_mean=float(np.nanmean(rel_repo)),
                mue_rel_repo_hbarc_spread=float(np.nanmax(rel_repo) - np.nanmin(rel_repo)),
                euler_total_max=float(np.nanmax(np.abs(euler))), euler_baryon_max=float(np.nanmax(np.abs(eul_b))))


class _Nuc:
    """Baryon-only TNTYST (T = 0) as a `nuc` object for via1.eos.matter.Matter.

    interp: 'nd3', 'nd5' (scipy.ndimage B-spline order 3/5 on the uniform (ln n, Y_q) grid) or 'rbs3'
    (RectBivariateSpline, k = 3).  nmin: lowest density node kept; sub_n, sub_y: (step, offset) subsampling."""

    def __init__(self, base=None, interp="nd3", nmin=0.005, nmax=2.5, sub_n=(1, 0), sub_y=(1, 0)):
        d = baryon_nodes(base)
        iN = np.where((d["nb"] >= nmin) & (d["nb"] <= nmax))[0][sub_n[1]::sub_n[0]]
        iY = np.arange(len(d["yq"]))[sub_y[1]::sub_y[0]]
        self.name = f"TNTYST-baryons[{interp},nmin={nmin},sub_n={sub_n},sub_y={sub_y}]"
        self.interp = interp
        self.lnn = np.log(d["nb"][iN]); self.yq = d["yq"][iY]
        self.ymin, self.ymax = float(self.yq[0]), float(self.yq[-1])
        self.nmin, self.nmax = float(np.exp(self.lnn[0])), float(np.exp(self.lnn[-1]))
        sl = np.ix_(iN, iY)
        raw = dict(P=d["Pb"][sl], eps=d["eb"][sl], mun=d["mun"][sl], dhad=d["dhad"][sl])
        self._g0 = np.array([self.lnn[0], self.yq[0]])
        self._dg = np.array([np.diff(self.lnn).mean(), np.diff(self.yq).mean()])
        self._sh = np.array([len(self.lnn), len(self.yq)])
        if interp.startswith("nd"):
            self.order = int(interp[2:])
            self._c = {k: ndimage.spline_filter(np.ascontiguousarray(v), order=self.order, mode="mirror")
                       for k, v in raw.items()}
        elif interp == "rbs3":
            self._s = {k: RectBivariateSpline(self.lnn, self.yq, v, kx=3, ky=3) for k, v in raw.items()}
        else:
            raise ValueError(interp)

    def _ev(self, key, n, Y):
        n, Y = np.broadcast_arrays(np.asarray(n, float), np.asarray(Y, float))
        if np.any(n < self.nmin * (1 - 1e-9)) or np.any(n > self.nmax * (1 + 1e-9)) or \
                np.any(Y < self.ymin - 1e-9) or np.any(Y > self.ymax + 1e-9):
            raise ValueError("outside table")
        if self.interp == "rbs3":
            return self._s[key].ev(np.log(n).ravel(), Y.ravel()).reshape(n.shape)
        idx = np.stack([(np.log(n) - self._g0[0]) / self._dg[0], (Y - self._g0[1]) / self._dg[1]])
        return ndimage.map_coordinates(self._c[key], idx.reshape(2, -1), order=self.order, mode="mirror",
                                       prefilter=False).reshape(n.shape)

    def nucleons(self, nn, np_, T):
        n = nn + np_; Y = np_ / n
        P = self._ev("P", n, Y); eps = self._ev("eps", n, Y)
        mun = self._ev("mun", n, Y); dh = self._ev("dhad", n, Y)
        z = np.zeros_like(P)
        return dict(P=P, eps=eps, s=z, mu_n=mun, mu_p=mun - dh)


class TNTYSTnpemu(Matter):
    """Cold TNTYST baryons + ideal e (and mu if regime='npemu')."""

    def __init__(self, regime="npemu", **kw):
        super().__init__(_Nuc(**kw), regime, None, photons=False, jac="fd")

    def equilibrium_T(self, n, T=0.0, Y0=None):
        n = float(n)
        lo, hi = self.nuc.ymin + 5e-4, min(self.nuc.ymax, 0.3) - 5e-4
        if self.regime == "npe":
            f = lambda y: float(self.state(n, 0.0, np.array([y]))["dmu"][0])
            return np.array([brentq(f, lo, hi, xtol=1e-14)])

        def F(Yp):
            ym = self._lepton_split(n, 0.0, Yp)
            return float(self.state(n, 0.0, np.array([Yp - ym, ym]))["dmu"][0]), ym
        Yp = brentq(lambda y: F(y)[0], lo, hi, xtol=1e-15, rtol=1e-13)
        ym = F(Yp)[1]
        return np.array([Yp - ym, ym])

    def moduli(self, n, T=0.0, Y=None, rel=0.01, channels=None):
        return super().moduli(n, 0.0, Y, rel=rel, channels=channels)

    def path(self, n, h):
        """M_U (frozen path) and M_R (equilibrium path) from P along explicitly solved paths, 4th order."""
        Y0 = self.equilibrium_T(n)
        cs, ws = (-2, -1, 1, 2), np.array([1, -8, 8, -1]) / 12.0
        PU = [float(self.state(n * (1 + c * h), 0.0, Y0)["P"]) for c in cs]
        PR = [float(self.state(n * (1 + c * h), 0.0, self.equilibrium_T(n * (1 + c * h)))["P"]) for c in cs]
        MU = float(np.dot(ws, PU) / h); MR = float(np.dot(ws, PR) / h)
        return MU, MR, MU - MR

    def gibbs_duhem(self, n, Y, rel=0.01):
        """Baryon-part consistency: dP_b/dn|_Y vs n d(mu_bar)/dn|_Y, mu_bar = (1-Y)mu_n + Y mu_p (T = 0)."""
        Yp = float(np.sum(Y)); h = rel * n
        def q(nn):
            d = self.nuc.nucleons(np.array(nn * (1 - Yp)), np.array(nn * Yp), np.array(0.0))
            return float(d["P"]), float((1 - Yp) * d["mu_n"] + Yp * d["mu_p"])
        (Pp, mp), (Pm, mm) = q(n + h), q(n - h)
        lhs = (Pp - Pm) / (2 * h); rhs = n * (mp - mm) / (2 * h)
        return lhs, rhs


VARIANTS = [
    dict(tag="nd3_all", interp="nd3", nmin=0.005),
    dict(tag="nd5_all", interp="nd5", nmin=0.005),
    dict(tag="rbs3_all", interp="rbs3", nmin=0.005),
    dict(tag="nd3_uniform", interp="nd3", nmin=N_UNIFORM),
    dict(tag="rbs3_uniform", interp="rbs3", nmin=N_UNIFORM),
    dict(tag="nd3_subY0", interp="nd3", nmin=0.005, sub_y=(2, 0)),
    dict(tag="nd3_subY1", interp="nd3", nmin=0.005, sub_y=(2, 1)),
    dict(tag="nd3_subN0", interp="nd3", nmin=0.005, sub_n=(2, 0)),
    dict(tag="nd3_subN1", interp="nd3", nmin=0.005, sub_n=(2, 1)),
]
RELS = (0.002, 0.01, 0.05, 0.1)


def one_point(m, n, rel):
    o = m.moduli(n, rel=rel)
    Y = o["Y"]
    r = dict(Ye=float(Y[0]), Ymu=float(Y[1]) if len(Y) > 1 else 0.0, Yp=float(np.sum(Y)), P=o["P"], eps=o["eps"],
             M_U=o["M_U"], M_R=o["M_R"], dM=o["dM"], dM_AB=o["dM_AB"],
             dM_ch0=o["dM_ch0"], dM_ch1=o.get("dM_ch1", 0.0))
    return r


def qloc(MR, dM):
    return 2 * np.sqrt(MR * (MR + dM)) / dM if dM > 0 else np.inf


def summarize(rows, chk=None):
    """Central value (nd3_all, rel = 0.01) and two conservative bounds per density:
    bound_all  = max over ALL variants of max(|dM_schur|, |dM_AB|)  (includes the density-subsampled grids
                 d ln n = 0.46, whose interpolant gives unphysical M_R -- kept as a stress test);
    bound_sane = same, restricted to variants whose M_R is within 5 % of the central M_R."""
    summ = dict(electron_check=chk, bound_all={}, bound_sane={}, central={}, table1={})
    for regime in ("npemu", "npe"):
        for ns in NSATS:
            for x in X:
                sel = [r for r in rows if r["regime"] == regime and r["nsat"] == ns and r["x"] == x]
                if not sel:
                    continue
                c = [r for r in sel if r["variant"] == "nd3_all" and r["rel"] == 0.01][0]
                sane = [r for r in sel if abs(r["M_R"] / c["M_R"] - 1) < 0.05]
                bnd = lambda rs: max(max(abs(r["dM"]), abs(r["dM_AB"])) for r in rs)
                key = f"{regime}_nsat{ns}_x{x}"
                summ["central"][key] = dict(dM=c["dM"], dM_AB=c["dM_AB"], dM_path=c.get("dM_path"),
                                            dM_e=c["dM_ch0"], dM_mu=c["dM_ch1"],
                                            M_R=c["M_R"], Ye=c["Ye"], Ymu=c["Ymu"], dM_over_MR=c["dM"] / c["M_R"],
                                            Qloc=qloc(c["M_R"], c["dM"]),
                                            sane_min=min(r["dM"] for r in sane), sane_max=max(r["dM"] for r in sane),
                                            sane_variants=sorted({r["variant"] for r in sane}))
                summ["bound_all"][key] = bnd(sel); summ["bound_sane"][key] = bnd(sane)
    capx2 = 252.07723268238558      # results/eos_rev3_tntyst_cap.csv, cap_099 at x = 2 (n_sat = 0.15)
    capmin = 136.88360895241541     # same file, minimum over x in [1, 3] (x = 1)
    for regime in ("npemu", "npe"):
        key = f"{regime}_nsat0.15_x2.0"
        c = summ["central"][key]["dM"]
        t = {}
        for bname in ("bound_all", "bound_sane"):
            b = summ[bname][key]
            tt = {}
            for k, z in CR.items():
                d = float(dM_from_zeta_cgs(z))
                tt[k] = dict(dM_CR=d, ratio=d / b, ratio_central=d / c if c > 0 else np.inf)
            tt["PRD_cap_min"] = dict(cap=capmin, ratio=capmin / b)
            tt["PRD_cap_at_2nsat"] = dict(cap=capx2, ratio=capx2 / b)
            t[bname] = tt
        summ["table1"][regime] = t
    return summ


def run(base=None):
    from .rev3_tntyst_table import TNTYSTCold
    chk = check_electrons(base)
    print("electron subtraction check:", chk)
    rows = []
    ref_npe = TNTYSTCold(base)
    for v in VARIANTS:
        kw = {k: val for k, val in v.items() if k != "tag"}
        for regime in ("npemu", "npe"):
            m = TNTYSTnpemu(regime, base=base, **kw)
            for ns in NSATS:
                for x in X:
                    n = x * ns
                    for rel in RELS:
                        if v["tag"] != "nd3_all" and rel not in (0.01, 0.05):
                            continue
                        try:
                            r = one_point(m, n, rel)
                        except ValueError as e:
                            print("skip", v["tag"], regime, n, rel, e); continue
                        r = dict(variant=v["tag"], regime=regime, nsat=ns, x=x, n=n, rel=rel, **r)
                        if v["tag"] == "nd3_all" and rel == 0.01:
                            PY = m.gibbs_duhem(n, np.array([r["Yp"]]))
                            r["GD_lhs"], r["GD_rhs"] = PY
                            MUp, MRp, dMp = m.path(n, 0.01)
                            r["dM_path"] = dMp
                            if regime == "npe":
                                o3 = ref_npe.moduli(n, rel=0.05)
                                r["rev3_Yeq"] = float(o3["Y"][0]); r["rev3_dM"] = o3["dM"]
                        rows.append(r)
                        print({k: (round(val, 6) if isinstance(val, float) else val) for k, val in r.items()},
                              flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0].keys()).index(k)
                  if k in rows[0] else 999)
    rows = [{k: r.get(k, np.nan) for k in keys} for r in rows]
    # ---------------- conservative bound and Table I ratios
    summ = summarize(rows, chk)
    print(summ)
    save_csv("eos_rev4_micro_tntyst_npemu.csv", rows, __file__,
             dict(table="CompOSE eos/107 TNTYST T=0 with electrons; electrons subtracted (hbar c=197.33), "
                        "ideal e + mu re-added", variants=VARIANTS, rels=RELS))
    save_json("eos_rev4_micro_tntyst_npemu_summary.json", summ, __file__,
              dict(bound="max over variants of max(|dM_schur|,|dM_AB|)"))
    return rows, summ


if __name__ == "__main__":
    run()
