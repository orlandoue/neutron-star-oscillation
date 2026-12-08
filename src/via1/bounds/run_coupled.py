"""Phase 2.3: two coupled channels, adversarial search for W/W_lin, W_lin = (pi/2) b^T G b A^2.

delta mu = G u (G SPD), du/dtheta = -Lam - b cos theta, s = sin theta.
Classes (Nelder-Mead with restarts over G, b, reaction vectors and rate laws):
  'gradient'      Lam = sum_r nu_r Gamma_r(nu_r . dmu), Gamma_r = c_r |A|^k_r sgn A (1 + alpha_r [A<0])
                  (each reaction rate depends only on its own affinity: gradient of a dissipation
                  potential -> covered by Theorem C2 of thmB.tex, expect <= 1)
  'common-mod'    as 'gradient' times a common factor exp(kappa s), 0<=kappa<=3 (time change -> K2 bound)
  'channel-mod-K' per-reaction factors exp(kappa_r s), 0 <= kappa_r <= K (not a gradient flow in any time)
  'sym-nongrad'   Lam = (L0 + |dmu|^2 L1) dmu, L0, L1 SPD (pointwise symmetric, not a gradient)
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_coupled
Output: results/bounds_coupled.csv
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from via1.provenance import save_csv
from via1.bounds.collocation import periodic_orbit_colloc_vec

SEED = 11
NG = 17


def build(x, cls, K):
    x = np.asarray(x)
    Lc = np.array([[np.exp(np.clip(x[0], -3, 3)), 0.0], [x[1], np.exp(np.clip(x[2], -3, 3))]])
    G = Lc @ Lc.T
    b = np.array([x[3], x[4]])
    if cls == "sym-nongrad":
        A0 = np.array([[np.exp(np.clip(x[5], -4, 4)), 0], [x[6], np.exp(np.clip(x[7], -4, 4))]])
        A1 = np.array([[np.exp(np.clip(x[8], -6, 6)), 0], [x[9], np.exp(np.clip(x[10], -6, 6))]])
        return G, b, {"L0": A0 @ A0.T, "L1": A1 @ A1.T}
    nu = np.array([[np.cos(x[5]), np.sin(x[5])], [np.cos(x[6]), np.sin(x[6])]])
    c = 10 ** np.clip(x[7:9], -4, 4)
    k = 1.0 + 3.5 * (1 + np.tanh(x[9:11]))          # [1, 8]
    alpha = 10 ** np.clip(x[11:13], -2, 2) - 1.0
    if cls == "gradient":
        kap = np.zeros(2)
    elif cls == "common-mod":
        kap = np.full(2, K * 0.5 * (1 + np.tanh(x[13])))
    else:
        kap = K * 0.5 * (1 + np.tanh(x[13:15]))
    return G, b, {"nu": nu, "c": c, "k": k, "alpha": alpha, "kappa": kap}


def make_lam(cls, par, gam):
    """gam: (B,) overall rate scale."""
    if cls == "sym-nongrad":
        L0, L1 = par["L0"], par["L1"]

        def Lam(mu, th):
            m2 = np.sum(mu ** 2, axis=-1, keepdims=True)
            return gam[:, None, None] * (np.einsum("ij,bnj->bni", L0, mu) + m2 * np.einsum("ij,bnj->bni", L1, mu))
        return Lam
    nu, c, k, al, kap = par["nu"], par["c"], par["k"], par["alpha"], par["kappa"]

    def Lam(mu, th):
        s = np.sin(th)[None, :]
        out = 0.0
        for r in range(2):
            A = np.einsum("j,bnj->bn", nu[r], mu)
            Gr = c[r] * np.exp(kap[r] * s) * np.abs(A) ** k[r] * np.sign(A) * np.where(A < 0, 1 + al[r], 1.0)
            out = out + Gr[..., None] * nu[r][None, None, :]
        return gam[:, None, None] * out
    return Lam


def ratio_max(x, cls, K, N=400, lg=(-4, 4), n0=NG, refine=2):
    G, b, par = build(x, cls, K)
    dM = float(b @ G @ b)
    if dM < 1e-8:
        return 0.0, 1.0
    lgs = np.linspace(*lg, n0)
    best, gb = -np.inf, 0.0
    dl = lgs[1] - lgs[0]
    for rr in range(refine + 1):
        gam = 10.0 ** lgs
        B = len(gam)
        res = periodic_orbit_colloc_vec(make_lam(cls, par, gam), np.broadcast_to(G, (B, 2, 2)),
                                        np.broadcast_to(b, (B, 2)), N=N)
        r = np.where(res["resid"] < 1e-8, res["W"] / (0.5 * np.pi * dM), -np.inf)
        i = int(np.argmax(r))
        if r[i] > best:
            best, gb = float(r[i]), float(lgs[i])
        lgs = np.linspace(gb - dl, gb + dl, 9); dl = lgs[1] - lgs[0]
    return best, 10 ** gb


def restart(args):
    cls, K, seed = args
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=15)
    f = lambda x: -ratio_max(x, cls, K)[0]
    res = minimize(f, x0, method="Nelder-Mead", options={"maxfev": 150, "adaptive": True, "xatol": 1e-3, "fatol": 1e-6})
    rv, g = ratio_max(res.x, cls, K, N=1600, n0=21, refine=3)
    G, b, par = build(res.x, cls, K)
    row = {"class": cls, "K": K, "seed": seed, "ratio_N400": -res.fun, "ratio_N1600": rv, "gamma_scale": g,
           "G": json.dumps(np.round(G, 5).tolist()), "b": json.dumps(np.round(b, 5).tolist()),
           "params": json.dumps({k_: np.round(np.asarray(v), 5).tolist() for k_, v in par.items()})}
    print(row, flush=True)
    return row


def main():
    tasks = []
    s = SEED
    for cls, K in [("gradient", 0.0), ("common-mod", 3.0), ("channel-mod", 1.0), ("channel-mod", 3.0),
                   ("sym-nongrad", 0.0)]:
        for r in range(2):
            tasks.append((cls, K, s)); s += 1
    with Pool(10) as pool:
        rows = pool.map(restart, tasks)
    save_csv("bounds_coupled.csv", rows, __file__, {"seed0": SEED, "maxfev": 150, "N_search": 400, "N_verify": 1600})


if __name__ == "__main__":
    main()
