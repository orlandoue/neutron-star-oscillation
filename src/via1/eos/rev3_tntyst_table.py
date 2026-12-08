"""Delta M of TNTYST (Togashi et al., NPA 961, 78 (2017), arXiv:1702.05324), the EoS of the
Chabanov & Rezzolla dynamics, from the composition-resolved CompOSE tables (downloaded 2026-12-01 with the user's
approval; NOT stored in the repository):
  T0 : "TNTYST(KOST2) variational EoS at zero temperature (with electrons)", compose.obspm.fr/eos/107,
       /download/2D/T0/Togashi/with_electrons/eos.zip, 812 414 bytes,
       sha256 1673324e...91b8 = eos.zip_checksum.txt (match).  Grid: n_B 110 pts (d ln n = 0.2303), Y_q 65 pts
       (0.01..0.65, dY = 0.01), T = 0.
  3D : "TNTYST(KOST2) variational EoS (with electrons)", compose.obspm.fr/eos/105,
       /download/3D/Togashi/with_electrons/eos.zip, 62 029 386 bytes, sha256 3d7fcfcd...dd92 = checksum (match).
       T 91 pts (0.1..398 MeV, d ln T = 0.0921), same n_B and Y_q grids.
Particles: n, p, nuclei (Thomas-Fermi), alpha, e-+, photons; NO muons (npe only).
Set VIA1_TNTYST_DIR to the folder containing T0/ and 3D/ (each with eos.thermo, eos.nb, eos.t, eos.yq).

Methods (as for SFHo/HS(DD2), src/via1/eos/compose.py): cubic B-spline interpolant in (ln n, Y_q) [T0] or
(ln T, ln n, Y_q) [3D]; frozen modulus at fixed Y_q (and s/n when T > 0); relaxed modulus along beta equilibrium
(naive delta mu = 0 for transparent matter; free nu_e gas at fixed Y_L for trapped matter).
Three Delta M estimates: (i) Schur complement of the 4th-order FD Jacobian (Matter._post 'dM'), (ii) Harris
A^T|B|^-1 A ('dM_AB'), (iii) path: M_U - n dP/dn along the equilibrium path (central FD).  Quality indicators:
Maxwell relation P_Y = -n^2 d(dmu)/dn|_Y, FD step convergence (rel in {0.01..0.2} of n; grid d ln n = 0.23), and
an interpolation-free estimate from the raw grid nodes (central differences on the table grid).

    VIA1_TNTYST_DIR=<dir> PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev3_tntyst_table [cold|hot|cap|all]
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.optimize import brentq
from .matter import Matter
from .compose import CompOSEMatter, load_table, _Dummy
from .constants import zeta_max_cgs, dM_from_zeta_cgs
from ..provenance import save_csv, save_json

BASE = os.environ.get("VIA1_TNTYST_DIR", "")
CR = {"low": 0.4e30, "medium": 1.0e30, "high": 2.4e30}
X = (1.0, 1.5, 2.0, 2.5, 3.0)
NSATS = (0.15, 0.16)
RELS = (0.01, 0.02, 0.05, 0.1, 0.2)


def qloc(MR, dM):
    return 2 * np.sqrt(MR * (MR + dM)) / dM if dM > 0 else np.inf


def load_table_T0(base):
    """Like compose.load_table but for a 2D (single-T) table; cache thermo.npz next to the table."""
    d = Path(base) / "T0"
    cache = d / "thermo.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    nb = np.loadtxt(d / "eos.nb", skiprows=2); yq = np.loadtxt(d / "eos.yq", skiprows=2)
    with open(d / "eos.thermo") as f:
        mn, mp = map(float, f.readline().split()[:2])
    raw = np.loadtxt(d / "eos.thermo", skiprows=1, usecols=range(10))
    shape = (1, len(nb), len(yq))
    idx = (raw[:, 0].astype(int) - 1, raw[:, 1].astype(int) - 1, raw[:, 2].astype(int) - 1)
    out = dict(T=np.array([0.0]), nb=nb, yq=yq, mn=np.array(mn), mp=np.array(mp))
    for j, key in enumerate(["p_nb", "s_nb", "mub", "muq", "mul", "f", "e"]):
        a = np.full(shape, np.nan); a[idx] = raw[:, 3 + j]; out[key] = a
    np.savez(cache, **out)
    return out


class TNTYSTCold(Matter):
    """T = 0 CompOSE table, npe. state() ignores T."""

    def __init__(self, base=None):
        super().__init__(_Dummy("TNTYST(CompOSE,T=0)"), "npe", None, photons=False)
        self.jac = "fd"
        t = load_table_T0(base or BASE)
        self.mn = float(t["mn"])
        iN = np.where((t["nb"] >= 0.005) & (t["nb"] <= 2.5))[0]
        self.nb = t["nb"][iN]; self.yq = t["yq"]
        self.grid = (np.log(self.nb), self.yq)
        self._g0 = np.array([g[0] for g in self.grid]); self._dg = np.array([g[1] - g[0] for g in self.grid])
        self._shape = np.array([len(g) for g in self.grid])
        nbg = self.nb[:, None]
        self.raw = dict(P=t["p_nb"][0][iN] * nbg, mul=t["mul"][0][iN] * self.mn,
                        e=(t["e"][0][iN] + 1) * self.mn * nbg)
        self._c = {k: ndimage.spline_filter(np.ascontiguousarray(v), order=3, mode="mirror")
                   for k, v in self.raw.items()}
        self.dlnn = float(np.diff(self.grid[0]).mean()); self.dY = float(np.diff(self.yq).mean())

    def _ev(self, key, n, Y):
        idx = np.stack([(np.log(n) - self._g0[0]) / self._dg[0], (Y - self._g0[1]) / self._dg[1]], axis=0)
        if np.any(idx < -1e-9) or np.any(idx[0] > self._shape[0] - 1 + 1e-9) or np.any(idx[1] > self._shape[1] - 1 + 1e-9):
            raise ValueError("outside table")
        sh = idx.shape[1:]
        return ndimage.map_coordinates(self._c[key], idx.reshape(2, -1), order=3, mode="mirror",
                                       prefilter=False).reshape(sh)

    def state(self, n, T, Y):
        n = np.asarray(n, float); Y = np.asarray(Y, float)
        Ye = Y[..., 0]
        n, Ye = np.broadcast_arrays(n, Ye)
        P = self._ev("P", n, Ye); mul = self._ev("mul", n, Ye); eps = self._ev("e", n, Ye)
        return dict(P=P, eps=eps, s=np.zeros_like(P), sbar=np.zeros_like(P), mu_l=mul, dmu=(-mul)[..., None], Yp=Ye)

    def equilibrium_T(self, n, T=0.0):
        f = lambda y: float(self.state(n, 0.0, np.array([y]))["dmu"][0])
        return np.array([brentq(f, 0.0105, 0.595, xtol=1e-13)])

    def moduli(self, n, T=0.0, Y=None, rel=0.05, channels=None):
        return super().moduli(n, 0.0, Y, rel=rel, channels=channels)


def path_dM(m, n, T, rel, o):
    """Delta M from M_U (Schur) minus n dP/dn along the equilibrium path at fixed T (T=0) -- isothermal."""
    h = rel * n
    Pp = float(m.state(n + h, T, m.equilibrium_T(n + h, T))["P"])
    Pm = float(m.state(n - h, T, m.equilibrium_T(n - h, T))["P"])
    MRp = n * (Pp - Pm) / (2 * h)
    MU_T = o["M_U_T"]
    return MU_T - MRp, MRp


def maxwell(m, n, T, Y, rel):
    h = rel * n; hy = 1e-3
    PY = (float(m.state(n, T, np.array([Y + hy]))["P"]) - float(m.state(n, T, np.array([Y - hy]))["P"])) / (2 * hy)
    dmun = (float(m.state(n + h, T, np.array([Y]))["dmu"][0]) - float(m.state(n - h, T, np.array([Y]))["dmu"][0])) / (2 * h)
    return PY, -n ** 2 * dmun


def grid_nodes(m):
    """Interpolation-free estimate at raw grid nodes: P, mu_l on nodes; Y_eq by linear interpolation of mu_l in Y
    between nodes; derivatives by 2nd-order central differences on the node grid (d ln n = 0.23, dY = 0.01)."""
    rows = []
    lnn = m.grid[0]; Yg = m.yq
    P, mul = m.raw["P"], m.raw["mul"]
    for i in range(1, len(lnn) - 1):
        n = np.exp(lnn[i])
        if not (0.12 <= n <= 0.6):
            continue
        # Y_eq at node i (mu_l = 0), linear in Y
        def yeq(j):
            s = mul[j]
            k = np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0]
            if len(k) == 0:
                return np.nan
            k = k[0]
            return Yg[k] - s[k] * (Yg[k + 1] - Yg[k]) / (s[k + 1] - s[k])
        y0 = yeq(i)
        if not np.isfinite(y0):
            continue
        j = int(np.clip(np.searchsorted(Yg, y0) - 1, 1, len(Yg) - 3))
        w = (y0 - Yg[j]) / (Yg[j + 1] - Yg[j])
        Pn = lambda ii: (1 - w) * P[ii, j] + w * P[ii, j + 1]
        dlog = lnn[i + 1] - lnn[i - 1]
        MU = (Pn(i + 1) - Pn(i - 1)) / dlog
        Pe = lambda ii: np.interp(yeq(ii), Yg, P[ii])
        MR = (Pe(i + 1) - Pe(i - 1)) / dlog
        rows.append(dict(n=n, Yeq=y0, M_U_grid=MU, M_R_grid=MR, dM_grid=MU - MR))
    return rows


def run_cold():
    m = TNTYSTCold()
    print("TNTYST T=0 grid d ln n =", m.dlnn, " dY =", m.dY)
    rows = []
    for ns in NSATS:
        for x in X:
            n = x * ns
            res = {}
            for rel in RELS:
                o = m.moduli(n, rel=rel)
                dMp, MRp = path_dM(m, n, 0.0, rel, o)
                res[rel] = (o, dMp, MRp)
            o, dMp, MRp = res[0.05]
            PY, mx = maxwell(m, n, 0.0, float(o["Y"][0]), 0.05)
            dms = [res[r][0]["dM"] for r in RELS]
            # (iv) slope method: Delta M = n^2 B (n dY_eq/dn)^2 with B = (1/n) d(dmu)/dY from the FD Jacobian
            slope = {}
            for hs in (0.05, 0.1, 0.2):
                yp = float(m.equilibrium_T(n * (1 + hs))[0]); ym = float(m.equilibrium_T(n * (1 - hs))[0])
                slope[hs] = n * (yp - ym) / (2 * hs * n)
            Bv = float(np.atleast_2d(o["B"])[0, 0])
            r_slope = {hs: n ** 2 * abs(Bv) * slope[hs] ** 2 for hs in slope}
            r = dict(nsat=ns, x=x, n=n, Yeq=float(o["Y"][0]), P=o["P"], eps=o["eps"], M_U=o["M_U"], M_R=o["M_R"],
                     dM_schur=o["dM"], dM_AB=o["dM_AB"], dM_path=dMp, M_R_path=MRp,
                     dM_over_MR=o["dM"] / o["M_R"], Qloc=qloc(o["M_R"], o["dM"]),
                     cR2=o["cR2"], cU2=o["cU2"], maxwell_PY=PY, maxwell_rhs=mx, maxwell_relerr=abs(PY / mx - 1),
                     dM_rel_spread=(max(dms) - min(dms)) / abs(o["dM"]),
                     n_dYeq_dn_h005=slope[0.05], n_dYeq_dn_h01=slope[0.1], n_dYeq_dn_h02=slope[0.2], B=Bv,
                     dM_slope_h005=r_slope[0.05], dM_slope_h01=r_slope[0.1], dM_slope_h02=r_slope[0.2],
                     zeta_max_1kHz=float(zeta_max_cgs(o["dM"])))
            for rl in RELS:
                r[f"dM_rel{rl}"] = res[rl][0]["dM"]
            for k, z in CR.items():
                d = float(dM_from_zeta_cgs(z))
                r[f"CR_{k}_dM"] = d; r[f"CR_{k}_over_TNTYST"] = d / o["dM"]
                r[f"CR_{k}_dM_over_MR"] = d / o["M_R"]; r[f"CR_{k}_Qloc"] = qloc(o["M_R"], d)
            rows.append(r)
            print(f"nsat={ns} x={x} n={n:.4f} Y={r['Yeq']:.4f} MR={o['M_R']:.2f} dM={o['dM']:.4f} "
                  f"AB={o['dM_AB']:.4f} path={dMp:.4f} slope={r['n_dYeq_dn_h01']:.4f} dMsl={r['dM_slope_h01']:.4f}/{r['dM_slope_h02']:.4f} spread={r['dM_rel_spread']:.3f} maxw={r['maxwell_relerr']:.3e}"
                  f" Q={r['Qloc']:.0f} CR/T: {r['CR_low_over_TNTYST']:.1f} {r['CR_medium_over_TNTYST']:.1f} "
                  f"{r['CR_high_over_TNTYST']:.1f}")
    save_csv("eos_rev3_tntyst_cold.csv", rows, __file__,
             dict(table="CompOSE eos/107 TNTYST T=0 with electrons", sha256="1673324e...91b8", rels=RELS))
    g = grid_nodes(m)
    for r in g:
        print("grid node", {k: round(v, 4) for k, v in r.items()})
    save_csv("eos_rev3_tntyst_cold_gridnodes.csv", g, __file__, dict(note="interpolation-free node estimate"))
    return rows, g


def run_hot():
    rows = []
    base = BASE

    def one(mm, n, T, label, YL=None):
        out = {}
        for rel in (0.02, 0.05, 0.1):
            o = mm.moduli(n, T, rel=rel)
            out[rel] = o
        o = out[0.05]
        dMp, MRp = path_dM(mm, n, T, 0.05, o)
        dms = [out[r]["dM"] for r in out]
        r = dict(regime=label, YL=YL if YL is not None else np.nan, T=T, n=n, x15=n / 0.15, Ye=float(o["Y"][0]),
                 sbar=o["sbar"], M_U=o["M_U"], M_R=o["M_R"], dM=o["dM"], dM_AB=o["dM_AB"],
                 dM_T=o["dM_T"], dM_path_T=dMp, dM_over_MR=o["dM"] / o["M_R"], Qloc=o["Qmin"],
                 rel_spread=(max(dms) - min(dms)) / max(abs(o["dM"]), 1e-30),
                 AB_vs_schur=abs(o["dM_AB"] / o["dM"] - 1) if o["dM"] else np.nan,
                 pathT_vs_schurT=abs(dMp / o["dM_T"] - 1) if o["dM_T"] else np.nan)
        r["reliable"] = bool(r["rel_spread"] < 0.1 and r["AB_vs_schur"] < 0.1 and r["pathT_vs_schurT"] < 0.1)
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    mt = CompOSEMatter("3D", "npe", base=base); mt.jac = "fd"
    for T in (1.0, 5.0, 10.0, 30.0):
        for x in (1.0, 1.5, 2.0, 2.5, 3.0):
            one(mt, x * 0.15, T, "transparent")
    for YL in (0.2, 0.3):
        mtr = CompOSEMatter("3D", "trapped", YL=YL, base=base); mtr.jac = "fd"
        for T in (10.0, 30.0):
            for x in (1.0, 1.5, 2.0, 2.5, 3.0):
                one(mtr, x * 0.15, T, "trapped", YL)
    save_csv("eos_rev3_tntyst_hot.csv", rows, __file__,
             dict(table="CompOSE eos/105 TNTYST 3D with electrons", sha256="3d7fcfcd...dd92",
                  reliable_if="FD-step spread, AB vs Schur, isothermal path vs Schur all < 10%"))
    return rows


def run_cap():
    from via1.sims.limiter_profile import hybrid, zeta_tau_PRD, zt_PRL, n_of_rho, ZETA_H, TAUL_RATIOS, MEV_FM3, RHO_H
    m = TNTYSTCold()
    x = np.round(np.arange(1.0, 3.0001, 0.05), 3)
    n = x * 0.15
    rows, summ = [], {}
    for xi, ni in zip(x, n):
        o = m.moduli(float(ni), rel=0.05)
        cs2, cap = hybrid(o["eps"], o["P"], o["M_R"], 0.0)
        row = dict(x=xi, n=ni, e_c=o["eps"], p_c=o["P"], M_R=o["M_R"], dM=o["dM"], cs2=float(cs2), cap_099=float(cap))
        for zh in ZETA_H:
            for tr in TAUL_RATIOS:
                z, tau = zeta_tau_PRD(ni, zh, tr)
                zt = float(z / tau / MEV_FM3)
                row[f"zt_{zh:.0e}_{tr:g}"] = zt; row[f"ratio_{zh:.0e}_{tr:g}"] = zt / float(cap)
        for c in ("low", "medium", "high"):
            row[f"zt_PRL_{c}"] = float(zt_PRL(ni, c))
        rows.append(row)
    xh = n_of_rho(RHO_H) / 0.15
    for zh in ZETA_H:
        for tr in TAUL_RATIOS:
            k = f"{zh:.0e}_{tr:g}"
            act = [r["x"] for r in rows if r[f"ratio_{k}"] > 1]
            summ[k] = dict(active_x=[min(act), max(act)] if act else None,
                           ratio_min_above_rho_h=min(r[f"ratio_{k}"] for r in rows if r["x"] >= xh),
                           ratio_at_2=float(np.interp(2.0, x, [r[f"ratio_{k}"] for r in rows])))
    summ["x_h"] = xh
    summ["cap_range"] = [min(r["cap_099"] for r in rows), max(r["cap_099"] for r in rows)]
    summ["cs2_max"] = max(r["cs2"] for r in rows)
    print(summ)
    save_csv("eos_rev3_tntyst_cap.csv", rows, __file__, dict(cmax=0.99, eos="TNTYST T=0 CompOSE, beta-eq npe"))
    save_json("eos_rev3_tntyst_cap_summary.json", summ, __file__, dict(cmax=0.99))
    return rows, summ


if __name__ == "__main__":
    import sys
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("cold", "all"):
        run_cold()
    if w in ("cap", "all"):
        run_cap()
    if w in ("hot", "all"):
        run_hot()
