"""External math audit (round 3): numbers for thmA.tex / thmB.tex.

Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_audit_math [part ...]
Parts:
  series     sympy expansion K_2 = 1 + c2 A^2 + c4 A^4 + O(A^6) for gamma = (1+A sin)^q,
             P1(0) = q/4, and the analytic maximum of Prop. counter (c)
                                           -> results/bounds_audit_K2_series.json
  box        interval-arithmetic proof of K_2 < 1 on q in [1.6, 4.8], 0 < A <= 0.3, with a
             certified lower bound of K_2 -> results/bounds_audit_K2_certified.json
  astar      certified first crossing A*(q) (K_2 = 1) on a q grid
                                           -> results/bounds_audit_K2_Astar.csv
  stair      interval proof of K_2 < 1 on the staircase 0 < A <= A*(q_cell_right) - 0.01
                                           -> results/bounds_audit_K2_staircase.json
  sharp      sharpness sequence of the 8/pi ceiling (exact orbit + onezone solver)
                                           -> results/bounds_audit_sharpness.csv
"""
from __future__ import annotations

import sys
import time

import mpmath as mp
import numpy as np
import sympy as sp

from via1.bounds import k2_power as kp
from via1.bounds import sharpness as sh
from via1.provenance import save_csv, save_json

Q_GRID = [1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2, 4.4, 4.6, 4.7, 4.8]


def part_series():
    q, A = sp.symbols("q A", positive=True)

    def b(p, m):
        return sp.prod([(p - j) for j in range(m)]) / sp.factorial(m)

    def mom(m):
        return sp.Integer(0) if m % 2 else sp.binomial(m, m // 2) / sp.Integer(4) ** (m // 2)

    def avg(p, extra, N=8):
        return sum(b(p, m) * A ** m * mom(m + extra) for m in range(N + 1))
    g0, g1, g2 = avg(q, 0), avg(q, 1), avg(q, 2)
    X = avg(-q, 0) - avg(-q, 2)
    K2sq = 4 * X * (g2 - g1 ** 2 / g0)
    ser = sp.series(sp.sqrt(K2sq), A, 0, 6).removeO()
    c2 = sp.factor(sp.simplify(ser.coeff(A, 2)))
    c4 = sp.factor(sp.simplify(ser.coeff(A, 4)))
    P = sp.expand(g0 - 4 * X * (g0 * g2 - g1 ** 2))
    P2 = sp.factor(sp.simplify(sp.series(P, A, 0, 4).removeO().coeff(A, 2)))
    P0 = sp.simplify(P.subs(A, 0))
    # numerical cross-check of the expansion against quadrature at small A
    chk = []
    for qq in (1.6, 3.0, 4.8):
        for AA in (0.01, 0.03):
            ex = kp.K2_mp(qq, AA, dps=40)
            ap = 1 + float(c2.subs(q, qq)) * AA ** 2 + float(c4.subs(q, qq)) * AA ** 4
            chk.append(dict(q=qq, A=AA, K2_quad=float(ex), K2_series=ap, diff_over_A6=float((ex - ap) / AA ** 6)))
    # Prop. counter (c): Im f = w (w^2+c^2) / ((w^2-c^2)^2 + 4 w^2), c^2 = 1+k^2; bound c/2
    w, k = sp.symbols("omega k", positive=True)
    p = sp.I * w
    f = p * (p + 1) / ((p + 1) ** 2 + k ** 2)
    imf = sp.simplify(sp.im(sp.expand_complex(f)))
    c = sp.sqrt(1 + k ** 2)
    form = w * (w ** 2 + c ** 2) / ((w ** 2 - c ** 2) ** 2 + 4 * w ** 2)
    x = sp.symbols("x", positive=True)
    gap = sp.factor(sp.expand(c ** 2 * (x ** 2 - 1) ** 2 + 4 * x ** 2 - 2 * x * (x ** 2 + 1)))
    data = dict(
        c2=str(c2), c4=str(c4), P_A0=str(P0), P_A2=str(P2),
        c2_values={str(qq): float(c2.subs(q, qq)) for qq in Q_GRID},
        c4_values={str(qq): float(c4.subs(q, qq)) for qq in Q_GRID},
        expansion_check=chk,
        counter_c=dict(Im_f_minus_form=str(sp.simplify(imf - form)),
                       gap_poly_in_x=str(gap),
                       gap_expected="(x-1)^2 [c^2 (x+1)^2 - 2x]",
                       gap_check=str(sp.simplify(gap - (x - 1) ** 2 * (c ** 2 * (x + 1) ** 2 - 2 * x)))),
    )
    save_json("bounds_audit_K2_series.json", data, __file__, {"truncation_order": 8})
    return data


def part_box():
    t = time.time()
    res = kp.certify_box(1.6, 4.8, Amax=0.3, nq0=320, nz=60, K=30, rho=0.6)
    # dense high-precision scan (reporting only)
    best = (2.0, None, None); worst = (0.0, None, None)
    for qq in np.linspace(1.6, 4.8, 33):
        for AA in np.linspace(0.01, 0.3, 30):
            v = float(kp.K2_mp(qq, AA, dps=20))
            if v < best[0]:
                best = (v, qq, AA)
            if v > worst[0]:
                worst = (v, qq, AA)
    res.update(seconds=time.time() - t, K2_min_scan=best[0], argmin_q=best[1], argmin_A=best[2],
               K2_max_scan=worst[0], argmax_q=worst[1], argmax_A=worst[2])
    save_json("bounds_audit_K2_certified.json", res, __file__,
              dict(q=[1.6, 4.8], Amax=0.3, nq0=320, nz=60, K=30, rho=0.6, iv_dps=kp.iv.dps))
    return res


def part_astar():
    rows = []
    for qq in Q_GRID:
        a = kp.Astar_mp(qq)
        c = kp.certify_Astar(qq, a, delta=1e-8, delta1=2e-3)
        rows.append(dict(q=qq, Astar=float(a), Astar_cert_lo=c["A_lo"], Astar_cert_hi=c["A_hi"],
                         certified=c["ok"], K_trunc=c["K"], rho=c["rho"], min_P1_lower=c["min_P1_lower"],
                         dP1_upper=c["dP1_upper"], tail=c["tail"],
                         Astar_quartic_approx=float(np.sqrt(16.0 / (qq ** 3 + 4 * qq ** 2 + 2 * qq - 8)))
                         if qq ** 3 + 4 * qq ** 2 + 2 * qq > 8 else None))
        print(rows[-1], flush=True)
    save_csv("bounds_audit_K2_Astar.csv", rows, __file__, dict(delta=1e-8, delta1=2e-3))
    return rows


def part_stair(width=0.1, margin=0.01):
    t = time.time()
    cells = []
    qs = np.round(np.arange(1.6, 4.8 + 1e-9, width), 10)
    ok_all = True
    for a, b in zip(qs[:-1], qs[1:]):
        Ab = float(kp.Astar_mp(float(b))) - margin
        rho = min(0.985, Ab + 0.5 * (1 - Ab))
        K = int(np.ceil(12 * np.log(10) / (-2 * np.log(Ab / rho)))) + 5
        stack = [(float(a), float(b), 0)]
        ok = True; nsub = 0
        while stack:
            lo, hi, d = stack.pop()
            enc = kp.P1Enclosure([lo, hi], K=K, rho=rho, Amax=Ab)
            zmax = Ab * Ab; nz = 200; good = True
            for j in range(nz):
                v = enc.P1(zmax * j / nz, zmax * (j + 1) / nz)
                if not v.a > 0:
                    good = False; break
            if good:
                nsub += 1
            elif d < 6:
                m = 0.5 * (lo + hi); stack += [(lo, m, d + 1), (m, hi, d + 1)]
            else:
                ok = False
        ok_all &= ok
        cells.append(dict(q_lo=float(a), q_hi=float(b), A_upper=Ab, K=K, rho=rho, subcells=nsub, ok=ok))
        print(cells[-1], flush=True)
    save_json("bounds_audit_K2_staircase.json", dict(ok=ok_all, cells=cells, seconds=time.time() - t), __file__,
              dict(width=width, margin=margin))


def part_sharp():
    rows = []
    for n in (1, 2, 4, 8, 16, 32, 64, 128):
        W, y0 = sh.W_exact(n)
        row = dict(n=n, delta=1.0 / n, Gamma=float(n) ** 2, eps=float(n) ** -2,
                   W_exact=float(W), ratio_exact=float(W) / (np.pi / 2), ceiling_ratio=8 / np.pi,
                   deficit=float(4 - W), deficit_bound=float(sh.error_bound(n)),
                   bound_holds=bool(0 <= 4 - W <= sh.error_bound(n)))
        if n in (2, 4, 8, 16):
            for N in (20000, 80000):
                Wo, res = sh.W_onezone(n, N=N)
                row[f"W_onezone_N{N}"] = Wo
                row[f"onezone_err_N{N}"] = Wo - float(W)
        rows.append(row)
        print(row, flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    save_csv("bounds_audit_sharpness.csv", rows, __file__,
             dict(delta="1/n", Gamma="n^2", eps="n^-2", solver="onezone.periodic_orbit (trapezoid)"))
    return rows


PARTS = dict(series=part_series, box=part_box, astar=part_astar, stair=part_stair, sharp=part_sharp)

if __name__ == "__main__":
    for p in (sys.argv[1:] or list(PARTS)):
        print("==", p, flush=True)
        PARTS[p]()
