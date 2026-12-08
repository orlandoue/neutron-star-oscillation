"""CompOSE 3D tables (T, n_B, Y_q) -> the same `Matter` interface (regimes 'npe' and 'trapped').

Tables used (downloaded 2026-11-23 from https://compose.obspm.fr):
  SFHo : "SFH(SFHo) (with electrons)", eos.zip 153 100 446 bytes. NOTE: its sha256
         (e72da328...) does NOT match the eos.zip_checksum.txt served next to it (abb880f8...); the zip
         passes its internal CRC test and contains files dated up to 2026-06 (the archive was re-packed
         after the checksum file was written).
  DD2  : "HS(DD2) (with electrons)", eos.zip 174 907 871 bytes, sha256 46cea8c8... (matches checksum).
They are not stored in the repository (size). Set VIA1_COMPOSE_DIR to a folder containing
  <name>/eos.thermo, eos.nb, eos.t, eos.yq   (name = 'sfho', 'dd2'); a cache <name>/thermo.npz is created.
eos.thermo columns (CompOSE manual): iT inb iyq, p/nb [MeV], s/nb, mu_b/m_n - 1, mu_q/m_n, mu_l/m_n,
  f/(nb m_n) - 1, e/(nb m_n) - 1, Nadd.  Chemical potentials: mu_n = mu_b, mu_p = mu_b + mu_q,
  mu_e = mu_l - mu_q  =>  mu_n - mu_p - mu_e = -mu_l.
The tables contain n, p, nuclei (NSE), e+-, photons; NO muons, NO neutrinos. Frozen composition means
fixed Y_q (= Y_e = Y_p in uniform matter). For trapped matter a free nu_e gas (g = 1, with antineutrinos) is
added here, with delta mu = mu_nu - mu_l. Interpolation: cubic tensor B-spline (scipy.ndimage) in
(ln T, ln n_B, Y_q); derivatives by finite differences of the interpolant with steps comparable to the
grid spacing (grid: d ln n = 0.092, dY_q = 0.01, d ln T = 0.092) -> accuracy of Delta M is limited by
the table resolution; the Maxwell relation P_Y = -n^2 d(dmu)/dn is reported as a quality indicator.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from scipy import ndimage
from .matter import Matter
from .fermi import massless, massless_mu_from_n

DEFAULT_DIR = os.environ.get("VIA1_COMPOSE_DIR", "")


def load_table(name, base=None):
    base = Path(base or DEFAULT_DIR) / name
    cache = base / "thermo.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    T = np.loadtxt(base / "eos.t", skiprows=2)
    nb = np.loadtxt(base / "eos.nb", skiprows=2)
    yq = np.loadtxt(base / "eos.yq", skiprows=2)
    with open(base / "eos.thermo") as f:
        mn, mp = map(float, f.readline().split()[:2])
    raw = np.loadtxt(base / "eos.thermo", skiprows=1, usecols=range(10))
    shape = (len(T), len(nb), len(yq))
    idx = (raw[:, 0].astype(int) - 1, raw[:, 1].astype(int) - 1, raw[:, 2].astype(int) - 1)
    out = dict(T=T, nb=nb, yq=yq, mn=np.array(mn), mp=np.array(mp))
    for j, key in enumerate(["p_nb", "s_nb", "mub", "muq", "mul", "f", "e"]):
        a = np.full(shape, np.nan); a[idx] = raw[:, 3 + j]; out[key] = a
    np.savez(cache, **out)
    return out


class _BSpline3:
    """Cubic tensor B-spline on the uniform (ln T, ln n, Y_q) grid (C^2 smooth)."""

    def __init__(self, coef, owner):
        self.c = coef; self.o = owner

    def __call__(self, pts):
        pts = np.asarray(pts, float)
        idx = (pts - self.o._g0) / self.o._dg
        if np.any(idx < -1e-9) or np.any(idx > self.o._shape - 1 + 1e-9):
            raise ValueError("CompOSE interpolation outside table range")
        flat = idx.reshape(-1, 3).T
        v = ndimage.map_coordinates(self.c, flat, order=3, mode="mirror", prefilter=False)
        return v.reshape(pts.shape[:-1])


class _Dummy:
    def __init__(self, name):
        self.name = name


class CompOSEMatter(Matter):
    """Matter built on a CompOSE table. regime 'npe' (neutrino-free) or 'trapped' (adds nu_e)."""

    def __init__(self, name, regime="npe", YL=None, base=None, nb_range=(0.01, 1.85), T_range=(0.1, 100.0)):
        assert regime in ("npe", "trapped")
        # jac="fd": a table has no nucleon model, so the semi-analytic Jacobian (jacobian_semi.py, the Matter default
        # since the external audit) does not apply; finite differences of the cubic table interpolant are used.
        super().__init__(_Dummy(f"{name.upper()}(CompOSE)"), regime, YL, photons=False, jac="fd")
        t = load_table(name, base)
        self.mn = float(t["mn"])
        iT = np.where((t["T"] >= T_range[0] * 0.7) & (t["T"] <= T_range[1] * 1.5))[0]
        iN = np.where((t["nb"] >= nb_range[0] * 0.6) & (t["nb"] <= nb_range[1] * 1.5))[0]
        sl = np.ix_(iT, iN, np.arange(len(t["yq"])))
        self.grid = (np.log(t["T"][iT]), np.log(t["nb"][iN]), t["yq"])
        nbg = t["nb"][iN][None, :, None]
        self.Tmin = t["T"][iT].min()
        self._g0 = np.array([g[0] for g in self.grid]); self._dg = np.array([g[1] - g[0] for g in self.grid])
        self._shape = np.array([len(g) for g in self.grid])
        mk = lambda a: _BSpline3(ndimage.spline_filter(np.ascontiguousarray(a), order=3, mode="mirror"), self)
        self._P = mk(t["p_nb"][sl] * nbg)
        self._s = mk(t["s_nb"][sl])
        self._mul = mk(t["mul"][sl] * self.mn)
        self._e = mk((t["e"][sl] + 1) * self.mn * nbg)
        self.dlnn = float(np.diff(self.grid[1]).mean()); self.dY = float(np.diff(t["yq"]).mean())
        self.dlnT = float(np.diff(self.grid[0]).mean())

    def state(self, n, T, Y):
        n = np.asarray(n, float); T = np.asarray(T, float); Y = np.asarray(Y, float)
        Ye = Y[..., 0]
        n, T, Ye = np.broadcast_arrays(n, T, Ye)
        T = np.maximum(T, self.Tmin)   # T = 0 requested -> lowest table temperature
        pts = np.stack([np.log(T), np.log(n), Ye], axis=-1)
        P = self._P(pts); s = self._s(pts) * n; mul = self._mul(pts); eps = self._e(pts)
        out = dict(mu_l=mul)
        if self.regime == "trapped":
            nnu = n * (self.YL - Ye)
            munu = massless_mu_from_n(nnu, T)
            v = massless(munu, T)
            P = P + v["P"]; eps = eps + v["eps"]; s = s + v["s"]
            dmu = (munu - mul)[..., None]; out["mu_nu"] = munu
        else:
            dmu = (-mul)[..., None]
        out.update(P=P, eps=eps, s=s, sbar=s / n, dmu=dmu, Yp=Ye)
        return out

    def equilibrium_T(self, n, T):
        from scipy.optimize import brentq
        f = lambda y: float(self.state(n, T, np.array([y]))["dmu"][0])
        lo, hi = 0.0105, 0.595
        return np.array([brentq(f, lo, hi, xtol=1e-13)])

    def moduli(self, n, T, Y=None, rel=None, channels=None):
        T = max(T, self.Tmin)
        # steps ~ 1/2 grid spacing (cubic interpolant: smooth, FD of the interpolant is exact enough)
        rel = rel if rel is not None else 0.03
        return super().moduli(n, T, Y, rel=rel, channels=channels)
