"""Checks for Theorem B' (one-zone, sine strain, linear rate law unless stated).

(a) K_2 is NOT always >= 1: gamma = exp(kappa cos 2 theta) and the physical separable prefactor
    gamma = (1 + A sin theta)^q (modified Urca: q = 2/3 + 6 t_T, t_T in [1/3, 2/3] -> q in [2.67, 4.67]).
(b) Direct-Urca threshold crossing: gamma(s) = 1 + (C-1) H((s - s_th)/w), smooth step (w = 0.02),
    a monotone, physically motivated prefactor; max over gamma_0 of W/W_lin.
(c) Large-amplitude modified Urca, gamma = (1 + A sin)^q with linear F: max over gamma_0 of W/W_lin.
Output: results/bounds_revision_K2.csv, results/bounds_revision_durca_step.csv, results/bounds_revision_murca_amp.csv
"""
from __future__ import annotations

import numpy as np

from via1.bounds.onezone import maximise_over_gamma
from via1.bounds.theory import sphere_factor
from via1.provenance import save_csv

LIN = lambda u: u


def part_a():
    rows = []
    for k in (0.5, 1.0, 2.0, 3.0):
        rows.append(dict(profile="exp(kappa cos 2theta)", param=k,
                         K2=sphere_factor(lambda th, k=k: np.exp(k * np.cos(2 * th)))))
    for q in (2.0 / 3 + 6 / 3, 2.0 / 3 + 6 * 2 / 3, 1.0 / 3 + 4 / 3, 1.0 / 3 + 4 * 2 / 3):
        for A in (0.1, 0.3, 0.5, 0.9):
            rows.append(dict(profile=f"(1+A sin)^q, q={q:.3f}", param=A,
                             K2=sphere_factor(lambda th, A=A, q=q: (1 + A * np.sin(th)) ** q)))
    save_csv("bounds_revision_K2.csv", rows, __file__, {})
    return rows


def step(th, C, sth, w=0.02):
    return 1 + (C - 1) * 0.5 * (1 + np.tanh((np.sin(th) - sth) / w))


def part_b():
    rows = []
    for C in (3.0, 10.0, 30.0, 1e3):
        for sth in (0.6, 0.75, 0.85, 0.95):
            mod = lambda th, C=C, sth=sth: step(th, C, sth)
            r, g = maximise_over_gamma(LIN, N=1500, lg_range=(-4.0, 3.0), n0=36, refine=2, modulation=mod)
            rows.append(dict(C=C, s_th_over_A=sth, ratio_max=r, gamma0=g, K2=sphere_factor(mod)))
            print(rows[-1], flush=True)
    save_csv("bounds_revision_durca_step.csv", rows, __file__, dict(w=0.02, law="linear"))
    return rows


def part_c():
    rows = []
    for q in (2.0 / 3 + 2.0, 2.0 / 3 + 4.0):
        for A in (0.1, 0.3, 0.5, 0.9):
            mod = lambda th, A=A, q=q: (1 + A * np.sin(th)) ** q
            r, g = maximise_over_gamma(LIN, N=1500, lg_range=(-4.0, 3.0), n0=36, refine=2, modulation=mod)
            rows.append(dict(q=q, A=A, ratio_max=r, gamma0=g, K2=sphere_factor(mod)))
            print(rows[-1], flush=True)
    save_csv("bounds_revision_murca_amp.csv", rows, __file__, dict(law="linear"))
    return rows


if __name__ == "__main__":
    for r in part_a():
        print(r)
    part_b()
    part_c()
