"""Chemical anharmonicity of real EoSs over a compression cycle (Proposition prop:nlthermo(c), thmB.tex).

Prop. 10(c): if the chemical stiffness G = d(delta mu)/dx|_n varies along the orbit within [G_min, G_max],
    W <= (3 G_max - G_min)/4 * ||dot y_eq|| ||y_eq - mean||,
whereas the constant-G ceiling (b) is (G_0/2) ||dot y_eq|| ||y_eq - mean|| = (pi/2) Delta M A_s^2 for a sine.
The factor multiplying the linear ceiling is therefore
    F = (3 G_max - G_min) / (2 G_0)          (F = 1 for constant G; F ~ 1 + 2 eps for G = G_0 (1 +- eps)).
Accessible region (derivation).  For delta n/n = A_s sin(wt), n ranges over [n(1-A_s), n(1+A_s)].  By the
invariance part of Prop. 10(a) the composition stays within the range [x_-, x_+] of the equilibrium path
x_eq(n') over that density range.  Linearising, d x_eq/d ln n = -A/G with A = n d(delta mu)/dn|_x (Harris'
notation; G = n B), so the excursion is |delta x| <= |A| A_s / G, and the largest departure from
equilibrium, reached for frozen composition, is |delta mu| <= G |delta x| = |A| A_s, i.e.
delta mu/T <= |A| A_s / T: this is the suprathermal range that the cycle can actually explore.  We evaluate G
(and A) on the whole rectangle [n(1-A_s), n(1+A_s)] x [x_-, x_+] (a superset of the orbit), computing x_eq
exactly (not linearised).
Channels.  npe mu matter has two compositions (Y_e, Y_mu) and G is a 2x2 SPD matrix; we report
(i) the electron-channel scalar G_ee = -d(delta mu_e)/dY_e|_{n, Y_mu} (convention: positive), and
(ii) the matrix spread: eigenvalues lambda of G_0^{-1/2} G G_0^{-1/2} over the rectangle (lambda = G/G_0 in
one channel), F_mat = (3 lambda_max - lambda_min)/2.  (ii) is the natural multichannel analogue; Prop. 10(c) is
proven for one channel.  Where the cycle crosses the muon threshold (Y_mu = 0 somewhere in the rectangle at T=0)
the muon channel opens/closes and only (i) is reported.
T = 0: derivatives by 4th-order central differences of Matter.state at fixed n.
T > 0: adiabatic cycle at fixed entropy per baryon s0 of the background; G at fixed (n, s):
    G_s = dmu_Y - dmu_T s_Y / s_T,  A_s = n (dmu_n - dmu_T s_n / s_T)  (same for each channel).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

N0 = 0.16          # fm^-3, density convention of the paper (main.tex, "Density convention")


def _fd4(f, x0, h):
    return (f(x0 - 2 * h) - 8 * f(x0 - h) + 8 * f(x0 + h) - f(x0 + 2 * h)) / (12 * h)


def stiffness_T0(m, n, Y, rel=1e-3):
    """G (k x k, positive convention -d dmu_i/dY_j) and A_i = n d dmu_i/dn at T = 0, arrays over points.
    n: (N,), Y: (N, k)."""
    n = np.asarray(n, float); Y = np.asarray(Y, float)
    k = Y.shape[1]
    G = np.zeros((len(n), k, k)); A = np.zeros((len(n), k))
    for j in range(k):
        h = rel * np.maximum(Y[:, j], 2e-3)
        # keep the stencil inside Y_j > 0 (muons: cold degenerate gas has mu ~ sqrt(m^2 + kF^2), kF ~ Y^(1/3))
        h = np.minimum(h, 0.2 * Y[:, j]) if np.all(Y[:, j] > 0) else h

        def f(c, j=j, h=h):               # dmu at Y_j + c h
            YY = Y.copy(); YY[:, j] = YY[:, j] + c * h
            with np.errstate(all="ignore"):
                return m.state(n, 0.0, YY)["dmu"]
        d = _fd4(f, 0.0, 1.0)             # derivative w.r.t. c; divide by h
        G[:, :, j] = -d / h[:, None]
    hn = rel * n
    dn = (m.state(n - 2 * hn, 0.0, Y)["dmu"] - 8 * m.state(n - hn, 0.0, Y)["dmu"]
          + 8 * m.state(n + hn, 0.0, Y)["dmu"] - m.state(n + 2 * hn, 0.0, Y)["dmu"]) / (12 * hn[:, None])
    A = n[:, None] * dn
    return G, A


def T_of_s(m, n, Y, s0, T_lo=0.3, T_hi=40.0):
    return np.array([brentq(lambda t: float(m.state(ni, t, Yi)["sbar"]) - s0, T_lo, T_hi, xtol=1e-12)
                     for ni, Yi in zip(n, Y)])


def stiffness_s(m, n, T, Y, rel=2e-3):
    """Isentropic G (positive convention) and A at (n, T, Y), T > 0, by 4th-order differences of state()."""
    n = np.asarray(n, float); T = np.asarray(T, float); Y = np.asarray(Y, float)
    N, k = Y.shape

    def F(nn, TT, YY):
        st = m.state(nn, TT, YY)
        return np.column_stack([st["dmu"], st["sbar"]])          # (N, k+1)

    def d_dir(var, h):
        out = []
        for c in (-2, -1, 1, 2):
            nn, TT, YY = n.copy(), T.copy(), Y.copy()
            if var == "n":
                nn = nn + c * h
            elif var == "T":
                TT = TT + c * h
            else:
                YY[:, var] = YY[:, var] + c * h
            out.append(F(nn, TT, YY))
        return (out[0] - 8 * out[1] + 8 * out[2] - out[3]) / (12 * h[:, None])
    dT = d_dir("T", rel * T)
    dn = d_dir("n", rel * n)
    dY = [d_dir(j, rel * np.maximum(Y[:, j], 2e-3)) for j in range(k)]
    sT = dT[:, k]
    G = np.zeros((N, k, k))
    for j in range(k):
        G[:, :, j] = -(dY[j][:, :k] - dT[:, :k] * (dY[j][:, k] / sT)[:, None])
    A = n[:, None] * (dn[:, :k] - dT[:, :k] * (dn[:, k] / sT)[:, None])
    return G, A


def _spread(G, G0):
    """Eigenvalues of G0^{-1/2} G G0^{-1/2} for each G (N, k, k)."""
    w, V = np.linalg.eigh(G0)
    Wm = V @ np.diag(w ** -0.5) @ V.T
    return np.array([np.linalg.eigvalsh(Wm @ g @ Wm) for g in G])


def cycle_box(m, nbar, As, T=0.0, nn=9, ny=5):
    """Equilibrium path over the cycle and the (n, x) rectangle; returns dict of grids and the background."""
    ns = nbar * (1 + As * np.linspace(-1, 1, nn))
    if T == 0.0:
        Yeq = np.array([m.equilibrium_T(x, 0.0) for x in ns])
        Y0 = m.equilibrium_T(nbar, 0.0); T0 = 0.0; s0 = None; Teq = np.zeros(nn)
    else:
        Y0 = m.equilibrium_T(nbar, T); T0 = T
        s0 = float(m.state(nbar, T, Y0)["sbar"])
        Yeq = []; Teq = []
        Tg, Yg = T, Y0
        for x in ns:
            Tg, Yg = m.equilibrium_s(x, s0, T_guess=Tg, Y0=Yg)
            Yeq.append(Yg); Teq.append(Tg)
        Yeq = np.array(Yeq); Teq = np.array(Teq)
    lo, hi = Yeq.min(axis=0), Yeq.max(axis=0)
    k = Yeq.shape[1]
    axes = [np.linspace(lo[j], hi[j], ny) for j in range(k)]
    grid = np.array(np.meshgrid(ns, *axes, indexing="ij")).reshape(1 + k, -1).T
    return dict(ns=ns, Yeq=Yeq, Teq=Teq, Y0=np.asarray(Y0, float), T0=T0, s0=s0, lo=lo, hi=hi, grid=grid)


def factor(Gmax, Gmin, G0):
    """Prop. 10(c) factor multiplying the linear ceiling: (3 Gmax - Gmin)/(2 G0)."""
    return (3.0 * Gmax - Gmin) / (2.0 * G0)


def analyse(m, nbar, As, T=0.0, nn=9, ny=5):
    b = cycle_box(m, nbar, As, T, nn, ny)
    pts = b["grid"]; n = pts[:, 0]; Y = pts[:, 1:]
    k = Y.shape[1]
    if T == 0.0:
        G, A = stiffness_T0(m, n, Y)
        G0, A0 = stiffness_T0(m, np.array([nbar]), b["Y0"][None, :])
    else:
        Tp = T_of_s(m, n, Y, b["s0"])
        G, A = stiffness_s(m, n, Tp, Y)
        G0, A0 = stiffness_s(m, np.array([nbar]), np.array([b["T0"]]), b["Y0"][None, :])
    G0 = G0[0]; A0 = A0[0]
    gee = G[:, 0, 0]; g0 = G0[0, 0]
    # split: (1) pure anharmonicity = variation with composition at FIXED n, relative to G on the
    # equilibrium path at that n; (2) density dependence of G and of Delta M_e = A_e^2/G_ee along x_eq(n).
    if T == 0.0:
        Geq, Aeq = stiffness_T0(m, b["ns"], b["Yeq"])
    else:
        Geq, Aeq = stiffness_s(m, b["ns"], b["Teq"], b["Yeq"])
    nn_ = len(b["ns"])
    r = gee.reshape(nn_, -1) / Geq[:, 0, 0][:, None]
    dMe = Aeq[:, 0] ** 2 / Geq[:, 0, 0]
    dMe0 = A0[0] ** 2 / g0
    out = dict(n_over_n0=nbar / N0, A_s=As, T=T, Ye0=float(b["Y0"][0]),
               dYe_range=float(b["hi"][0] - b["lo"][0]),
               Gee0=float(g0), Gee_max_over_min=float(gee.max() / gee.min()),
               Gee_max_over_G0=float(gee.max() / g0), Gee_min_over_G0=float(gee.min() / g0),
               F_e=float(factor(gee.max(), gee.min(), g0)),
               anh_r_max=float(r.max()), anh_r_min=float(r.min()),
               F_anh=float((3 * r.max() - r.min()) / 2),
               Geq_max_over_min=float(Geq[:, 0, 0].max() / Geq[:, 0, 0].min()),
               dMe_path_max_over_0=float(dMe.max() / dMe0), dMe_path_min_over_0=float(dMe.min() / dMe0),
               A_e0=float(A0[0]), A_e_max_over_min=float(np.abs(A[:, 0]).max() / np.abs(A[:, 0]).min()),
               dmu_max_e=float(abs(A0[0]) * As),
               dYe_linear=float(abs(A0[0]) * As / g0),
               # all channels relax along x_eq(n):  dY/dln n = G^{-1} A  (G positive convention)
               dYe_linear_allch=float(abs(np.linalg.solve(G0, A0)[0]) * As)
               if np.all(np.isfinite(G0)) else float("nan"))
    if T > 0:
        out["dmu_over_T_max"] = out["dmu_max_e"] / T
    mu_ok = k == 2 and np.all(Y[:, 1] > 1e-4)
    if k == 2:
        out["Ymu0"] = float(b["Y0"][1]); out["Ymu_min"] = float(Y[:, 1].min())
        out["muon_threshold_crossed"] = not mu_ok
        if mu_ok:
            lam = _spread(G, G0)
            out["lam_max"] = float(lam.max()); out["lam_min"] = float(lam.min())
            out["F_mat"] = float((3 * lam.max() - lam.min()) / 2)
            out["A_mu0"] = float(A0[1])
            out["dmu_max_mu"] = float(abs(A0[1]) * As)
    return out


# --------------------------------------------------------------------------- actual work with the real EoS
def actual_work_ratio(m, nbar, As, ng=31, N=2000, nspl=41):
    """One-zone cycle with the REAL (nonlinear) cold thermodynamics of the EoS, electron channel, Y_mu frozen at
    its background value, linear rate dY_e/dtheta = g * dmu_e(n, Y_e) (theta = omega t), strain s = ln(n/nbar) =
    As sin(theta).  Work (entropy production) per baryon per cycle W = oint dmu dY_e = oint g dmu^2 dtheta.
    Returned: max over g of W / W_lin, W_lin = (pi/2) (A_e^2/G_ee) As^2 at the background (Harris Delta M per
    baryon), and also the ratio to (pi/2) max_s Delta M_e(s) As^2 along the frozen-Y_mu equilibrium path.
    dmu is tabulated on a (ln n, Y_e) grid covering the cycle and interpolated with a bicubic spline."""
    from scipy.interpolate import RectBivariateSpline
    Y0 = np.asarray(m.equilibrium_T(nbar, 0.0), float)
    k = len(Y0)
    ymu = Y0[1] if k == 2 else None
    G0, A0 = stiffness_T0(m, np.array([nbar]), Y0[None, :])
    G = G0[0, 0, 0]; A = A0[0, 0]
    dY = abs(A) * As / G
    ls = np.linspace(-1.15 * As, 1.15 * As, nspl)
    # Y_e range: equilibrium (Y_mu frozen) at the extreme densities, plus a margin
    from scipy.optimize import brentq as _bq

    def ye_eq(nn):
        g = lambda ye: float(m.state(nn, 0.0, np.array([ye] + ([ymu] if k == 2 else [])))["dmu"][0])
        return _bq(g, 1e-4, 0.45, xtol=1e-14)
    ends = [ye_eq(nbar * np.exp(c * As)) for c in (-1.15, 1.15)] + [Y0[0]]
    lo, hi = min(ends), max(ends)
    mar = max(0.75 * (hi - lo), 2.5 * dY)
    ys = np.linspace(max(lo - mar, 1e-4), hi + mar, nspl)
    LN, YE = np.meshgrid(ls, ys, indexing="ij")
    YY = np.stack([YE.ravel()] + ([np.full(YE.size, ymu)] if k == 2 else []), axis=-1)
    dmu = m.state(nbar * np.exp(LN.ravel()), 0.0, YY)["dmu"][:, 0].reshape(LN.shape)
    spl = RectBivariateSpline(ls, ys, dmu, kx=3, ky=3)
    f = lambda s, y: spl.ev(s, y)
    fy = lambda s, y: spl.ev(s, y, dy=1)
    h = 2 * np.pi / N
    th = np.arange(N + 1) * h

    def flow(y0, gs):
        y = y0.copy(); dy = np.ones_like(y); W = np.zeros_like(y)
        for i in range(N):
            t0 = th[i]
            def rhs(t, yy, dd):
                s = As * np.sin(t); mu = f(s, yy)
                return gs * mu, gs * fy(s, yy) * dd, gs * mu * mu
            k1 = rhs(t0, y, dy); k2 = rhs(t0 + h / 2, y + h / 2 * k1[0], dy + h / 2 * k1[1])
            k3 = rhs(t0 + h / 2, y + h / 2 * k2[0], dy + h / 2 * k2[1]); k4 = rhs(t0 + h, y + h * k3[0], dy + h * k3[1])
            y = y + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            dy = dy + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            W = W + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        return y, dy, W
    def run(gs):
        y = np.full(len(gs), Y0[0])
        for it in range(30):                       # Newton on the Poincare map
            y1, d1, W = flow(y, gs)
            step = (y1 - y) / (1 - d1)
            y = y + step
            if np.max(np.abs(step)) < 1e-13:
                break
        y1, d1, W = flow(y, gs)
        return W, float(np.max(np.abs(y1 - y)))
    gs = np.geomspace(0.05, 20.0, ng) / G
    W, res1 = run(gs)
    j = int(np.argmax(W))
    edge = j in (0, len(gs) - 1)
    gs2 = np.geomspace(gs[max(j - 1, 0)], gs[min(j + 1, len(gs) - 1)], 15)     # refinement
    W2, res2 = run(gs2)
    gs = np.concatenate([gs, gs2]); W = np.concatenate([W, W2]); res = max(res1, res2)
    Wlin = 0.5 * np.pi * A * A / G * As * As
    # Delta M_e(s) along the equilibrium path with Y_mu frozen
    sp = As * np.linspace(-1, 1, 21)
    dMs = []
    for s in sp:
        from scipy.optimize import brentq
        ye = brentq(lambda yy: float(f(s, yy)), ys[0], ys[-1])
        Gs = -float(spl.ev(s, ye, dy=1)); As_ = float(spl.ev(s, ye, dx=1))
        dMs.append(As_ * As_ / Gs)
    r = W / Wlin
    i = int(np.argmax(r))
    return dict(ratio_max=float(r[i]), gG_at_max=float(gs[i] * G), ratio_to_max_path_dM=float(W[i] / (0.5 * np.pi * max(dMs) * As * As)),
                dM_path_max_over_0=float(max(dMs) / (A * A / G)), periodicity_residual=res, edge=bool(edge))
