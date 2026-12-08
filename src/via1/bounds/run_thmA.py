"""Theorem A numerics: random discrete spectra, continuous spectra, counterexamples.

Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_thmA
Outputs: results/bounds_thmA.json, results/bounds_thmA_HN.csv
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from via1.provenance import save_json, save_csv
from via1.bounds.linear import (debye, tan_bound, max_over_w, havriliak_negami, hn_distribution,
                                lognormal_M, inertial, coupled_channels, coupled_debye_decomposition,
                                kk_sum_rule)

SEED = 20261123
N_RANDOM = 20000


def ratios(Mfun, MR, MU, lw=(-7, 7)):
    dM = MU - MR
    im, w_im = max_over_w(lambda w: np.imag(Mfun(w)) / (dM / 2), *lw)
    tn, w_tn = max_over_w(lambda w: (np.imag(Mfun(w)) / np.real(Mfun(w))) / tan_bound(MR, MU), *lw)
    return im, w_im, tn, w_tn


def random_spectra(rng):
    worst_im = worst_tan = 0.0
    worst_cfg = None
    multi_max = 0.0
    for _ in range(N_RANDOM):
        n = int(rng.integers(1, 21))
        MR = 1.0
        dMtot = 10 ** rng.uniform(-3, 2)
        wts = 10 ** rng.uniform(-4, 0, n); wts = wts / wts.sum() * dMtot
        tau = 10 ** rng.uniform(-3, 3, n)
        f = lambda w: debye(w, MR, wts, tau)
        im, _, tn, _ = ratios(f, MR, MR + dMtot, lw=(-5, 5))
        if max(im, tn) > max(worst_im, worst_tan):
            worst_cfg = {"n": n, "dM": dMtot, "weights": wts.tolist(), "tau": tau.tolist()}
        worst_im = max(worst_im, im); worst_tan = max(worst_tan, tn)
        if n >= 2 and np.ptp(np.log10(tau)) > 0.01:
            multi_max = max(multi_max, im)
    return {"n_spectra": N_RANDOM, "max_Im_ratio": worst_im, "max_tan_ratio": worst_tan,
            "max_Im_ratio_multichannel_distinct_tau": multi_max, "worst_config": worst_cfg}


def equality_cases():
    MR, dM = 1.0, 0.3
    out = {}
    im, w_im, tn, w_tn = ratios(lambda w: debye(w, MR, [dM], [1.0]), MR, MR + dM)
    out["single"] = {"Im_ratio": im, "w_tau_at_Im_max": w_im, "tan_ratio": tn, "w_tau_at_tan_max": w_tn,
                     "predicted_w_tau_tan": float(np.sqrt(MR / (MR + dM)))}
    two = []
    for r in [1.0, 1.01, 1.1, 1.5, 2, 3, 10, 100]:
        f = lambda w: debye(w, MR, [dM / 2, dM / 2], [1.0, r])
        im, _, tn, _ = ratios(f, MR, MR + dM)
        two.append({"tau_ratio": r, "Im_ratio": im, "tan_ratio": tn})
    out["two_equal_channels"] = two
    return out


def continuous():
    MR, MU = 1.0, 1.5
    res = {"lognormal": [], "cole_cole": []}
    for sig in [0.05, 0.3, 1.0, 2.0, 4.0]:
        im, _, tn, _ = ratios(lambda w: lognormal_M(w, MR, MU - MR, 1.0, sig), MR, MU)
        res["lognormal"].append({"sigma_ln_tau": sig, "Im_ratio": im, "tan_ratio": tn})
    for beta in [0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 1.95]:
        f = lambda w: havriliak_negami(w, MR, MU, 1.0, beta, 1.0)
        im, _, tn, _ = ratios(f, MR, MU)
        lx = np.linspace(-30, 30, 6001)
        gmin = float(np.min(hn_distribution(lx, beta, 1.0)))
        passive = bool(np.all(np.imag(f(np.logspace(-6, 6, 4001))) >= -1e-14))
        res["cole_cole"].append({"beta": beta, "Im_ratio": im, "Im_ratio_exact_at_wtau1": float(np.tan(np.pi * beta / 4)),
                                 "tan_ratio": tn, "min_density": gmin, "passive": passive,
                                 "KK_sum_over_dM": kk_sum_rule(f) / (MU - MR)})
    rows = []
    for alpha in [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]:
        for gam in [0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]:
            f = lambda w: havriliak_negami(w, MR, MU, 1.0, alpha, gam)
            ws = np.logspace(-6, 6, 4001)
            passive = bool(np.all(np.imag(f(ws)) >= -1e-14))
            im, _, tn, _ = ratios(f, MR, MU)
            lx = np.linspace(-40, 40, 8001)
            g = hn_distribution(lx, alpha, gam)
            norm = float(np.trapezoid(g, lx))
            rows.append({"alpha": alpha, "gamma": gam, "alpha_gamma": alpha * gam,
                         "stieltjes_condition": bool(alpha <= 1 and alpha * gam <= 1),
                         "min_density": float(g.min()), "density_norm": norm, "passive": passive,
                         "Im_ratio": im, "tan_ratio": tn})
    return res, rows


def counterexamples():
    MR, MU = 1.0, 1.5
    dM = MU - MR
    out = {"inertial": []}
    for G in [0.05, 0.2, 1.0, 2.0, 4.0]:
        f = lambda w: inertial(w, MR, MU, 1.0, G)
        im, w_im, tn, _ = ratios(f, MR, MU)
        out["inertial"].append({"Gamma_over_w0": G, "Im_ratio": im, "predicted_Im_ratio_at_w0": 2.0 / G,
                                "tan_ratio": tn, "KK_sum_over_dM": kk_sum_rule(f) / dM,
                                "passive": bool(np.all(np.imag(f(np.logspace(-6, 6, 4001))) >= -1e-14))})
    # non-reciprocal (non-Onsager) two-channel mixture: G = I, L = [[1, k], [-k, 1]], b = (1, 0)
    nr = []
    for k in [0.0, 0.5, 1.0, 3.0, 10.0]:
        L = np.array([[1.0, k], [-k, 1.0]])
        f = lambda w: coupled_channels(w, MR, np.eye(2), L, np.array([np.sqrt(dM), 0.0]))
        im, w_im, tn, _ = ratios(f, MR, MU, lw=(-4, 4))
        nr.append({"k_antisym": k, "Im_ratio": im, "w_at_max": w_im, "tan_ratio": tn,
                   "eigs_LG": [str(e) for e in np.linalg.eigvals(L)],
                   "KK_sum_over_dM": kk_sum_rule(f, -5, 5) / dM})
    out["nonreciprocal_two_channel"] = nr
    return out


def onsager_random(rng, n_trials=2000):
    worst = 0.0; decomp_err = 0.0
    for _ in range(n_trials):
        n = int(rng.integers(2, 5))
        A = rng.normal(size=(n, n)); G = A @ A.T + 0.05 * np.eye(n)
        B = rng.normal(size=(n, n)); L = B @ B.T * 10 ** rng.uniform(-2, 2)
        b = rng.normal(size=n)
        MR = 1.0; dM = float(b @ G @ b); MU = MR + dM
        f = lambda w: coupled_channels(w, MR, G, L, b)
        im, _, tn, _ = ratios(f, MR, MU, lw=(-5, 5))
        worst = max(worst, im, tn)
        lam, m = coupled_debye_decomposition(G, L, b)
        ws = np.logspace(-3, 3, 7)
        pos = lam > 1e-12
        Md = MR + np.array([np.sum(m[pos] * 1j * w / (1j * w + lam[pos])) + np.sum(m[~pos]) for w in ws])
        decomp_err = max(decomp_err, float(np.max(np.abs(Md - f(ws)))))
    return {"n_trials": n_trials, "max_ratio_Im_or_tan": worst, "max_debye_decomposition_error": decomp_err}


def main():
    rng = np.random.default_rng(SEED)
    data = {"random_discrete": random_spectra(rng), "equality": equality_cases()}
    cont, hn_rows = continuous()
    data["continuous"] = cont
    data["counterexamples"] = counterexamples()
    data["onsager_coupled"] = onsager_random(rng)
    params = {"seed": SEED, "N_random": N_RANDOM, "MR": 1.0}
    save_json("bounds_thmA.json", data, __file__, params)
    save_csv("bounds_thmA_HN.csv", hn_rows, __file__, params)
    import json
    print(json.dumps({k: v for k, v in data.items() if k != "continuous"}, indent=1, default=float)[:4000])
    print(json.dumps(cont, indent=1)[:3000])
    for r in hn_rows:
        print(r)


if __name__ == "__main__":
    main()
