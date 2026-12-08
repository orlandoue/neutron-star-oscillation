"""Re-verification of the largest W/W_lin values with the L-stable backward-Euler scheme.

Reason: for extremely stiff laws (e.g. exp(lam u) with lam = 100) the implicit trapezoid (A- but not
L-stable) rings and over-estimates W (diagnosed by W - W2 = O(0.05) not decreasing with N; Radau and BE
agree with each other).  Here every candidate with ratio > 0.95 from bounds_stategamma_A.csv and
bounds_adversarial.csv is recomputed with BE at N = 8000 and 16000, re-maximised over gamma, and
Richardson-extrapolated (BE is first order): W_ext = 2 W_16000 - W_8000.
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_verify_be
Output: results/bounds_verified_BE.csv
"""
from __future__ import annotations

import csv
import json
from multiprocessing import Pool

import numpy as np

from via1.provenance import ROOT, save_csv
from via1.bounds.scan import scan
from via1.bounds.rate_laws import LAWS
from via1.bounds.theory import sphere_factor_exp, sphere_factor
from via1.bounds import run_adversarial as adv


def read(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def be_max(make_R, lam, g0):
    out = {}
    for N in (8000, 16000):
        o = scan(make_R, np.array([lam]), N=N, method="be", lg_range=(np.log10(g0) - 0.6, np.log10(g0) + 0.6),
                 n0=13, refine=2)
        out[N] = (float(o["ratio"][0]), float(o["gamma"][0]), float(o["W_minus_W2"][0]))
    return out


def task(item):
    kind, d = item
    if kind == "A":
        F = LAWS[d["law"]][0]; kap = float(d["kappa"]); lam = float(d["lam_at_max"])
        mk = lambda G, P: (lambda u, th: G * np.exp(kap * np.sin(th)) * F(P * u) / P)
        K2 = float(sphere_factor_exp(np.array([kap]))[0])
        label = f"A: {d['law']} kappa={kap:g} lam={lam:.3g}"
        g0 = float(d["gamma0_at_max"])
    else:
        p = (np.array(json.loads(d["c"])), np.array(json.loads(d["kappa"])), np.array(json.loads(d["k_exp"])),
             np.array(json.loads(d["alpha"])))
        mk = adv.make_rate(p); lam = 1.0; g0 = float(d["gamma0"])
        K2 = float("nan")    # not factorised: no K2 theorem
        label = f"adversarial {d['class']} K={d['K']} seed={d['seed']}"
    r = be_max(mk, lam, g0)
    ext = 2 * r[16000][0] - r[8000][0]
    row = {"case": label, "ratio_trap_scan": float(d.get("ratio_max", d.get("ratio_N3000"))),
           "ratio_BE_8000": r[8000][0], "ratio_BE_16000": r[16000][0], "ratio_BE_richardson": ext,
           "gamma": r[16000][1], "W_minus_W2_BE16000": r[16000][2], "K2_bound": K2}
    print(row, flush=True)
    return row


def main():
    items = [("A", d) for d in read("bounds_stategamma_A.csv") if float(d["ratio_max"]) > 0.95]
    items += [("adv", d) for d in read("bounds_adversarial.csv") if float(d["ratio_N3000"]) > 0.95]
    with Pool(min(10, len(items))) as pool:
        rows = pool.map(task, items)
    save_csv("bounds_verified_BE.csv", rows, __file__, {"N": [8000, 16000], "method": "backward Euler + Richardson"})


if __name__ == "__main__":
    main()
