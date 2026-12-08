"""Symbolic verification of the algebraic steps in thmA.tex / thmB.tex.

Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.sympy_checks
Output: results/bounds_sympy_checks.json  (each check: statement, sympy residual, passed)
"""
from __future__ import annotations

import sympy as sp

from via1.provenance import save_json


def checks():
    out = {}
    t, w, A, a, b, g, tau = sp.symbols("t omega A a b gamma tau", positive=True)
    v, gg = sp.symbols("v g", real=True)

    # (B1) pointwise identity behind the sphere: with b sdot = -(v+g),
    #      (v + b sdot/2)^2 = (b sdot/2)^2 - v g
    bsd = -(v + gg)
    r = sp.simplify((v + bsd / 2) ** 2 - ((bsd / 2) ** 2 - v * gg))
    out["B1_sphere_identity"] = {"residual": str(r), "passed": r == 0}

    # (B2) sine norms: ||sdot|| ||s|| = pi A^2 over one period, <s, sdot> = 0
    s = A * sp.sin(w * t); sd = sp.diff(s, t); T = 2 * sp.pi / w
    n1 = sp.integrate(sd ** 2, (t, 0, T)); n2 = sp.integrate(s ** 2, (t, 0, T))
    r = sp.simplify(sp.sqrt(n1 * n2) - sp.pi * A ** 2)
    r2 = sp.simplify(sp.integrate(s * sd, (t, 0, T)))
    out["B2_sine_norms"] = {"residual": str(r), "residual_orth": str(r2), "passed": r == 0 and r2 == 0}

    # (B3) linear rate: periodic solution of u' + gamma u = -b sdot, W = -a oint u sdot
    c1, c2 = sp.symbols("c1 c2")
    u = c1 * sp.sin(w * t) + c2 * sp.cos(w * t)
    eqs = sp.expand(sp.diff(u, t) + g * u + b * sd)
    sol = sp.solve([eqs.coeff(sp.sin(w * t)), eqs.coeff(sp.cos(w * t))], [c1, c2], dict=True)[0]
    W = sp.simplify(sp.integrate(-a * u.subs(sol) * sd, (t, 0, T)))
    Wexp = sp.pi * a * b * A ** 2 * (w / g) / (1 + (w / g) ** 2)
    r = sp.simplify(W - Wexp)
    gstar = sp.solve(sp.diff(Wexp, g), g)
    Wmax = sp.simplify(Wexp.subs(g, gstar[0]))
    out["B3_linear_work"] = {"W": str(W), "residual": str(r), "argmax_gamma": str(gstar),
                             "Wmax": str(Wmax), "passed": r == 0 and sp.simplify(Wmax - sp.pi * a * b * A ** 2 / 2) == 0}

    # (B4) equality case of the sphere bound: u* = -(bA/2)(sin wt + cos wt) solves u' + w u = -b sdot
    us = -(b * A / 2) * (sp.sin(w * t) + sp.cos(w * t))
    r = sp.simplify(sp.diff(us, t) + w * us + b * sd)
    out["B4_equality_orbit"] = {"residual": str(r), "passed": r == 0}

    # (B5) Wirtinger for a trigonometric polynomial (sum_k=1..3): int u'^2 - w^2 int (u - ubar)^2 >= 0
    ak = sp.symbols("a1:4", real=True); bk = sp.symbols("b1:4", real=True)
    up = sum(ak[k] * sp.sin((k + 1) * w * t) + bk[k] * sp.cos((k + 1) * w * t) for k in range(3))
    diff = sp.simplify(sp.integrate(sp.diff(up, t) ** 2, (t, 0, T)) - w ** 2 * sp.integrate(up ** 2, (t, 0, T)))
    expected = sp.pi / w * w ** 2 * sum(((k + 1) ** 2 - 1) * (ak[k] ** 2 + bk[k] ** 2) for k in range(3))
    r = sp.simplify(diff - expected)
    out["B5_wirtinger_parseval"] = {"residual": str(r), "passed": r == 0}

    # (B6) K2 series for gamma = exp(kappa sin): 2 sqrt((I1/k)(I0 - I1/k - I1^2/I0)) = 1 + k^4/128 + O(k^6)
    k = sp.symbols("kappa", positive=True)
    # truncated power series of I_0, I_1 (exact to O(k^12)); sympy cannot expand besseli quotients
    I0 = sum((k / 2) ** (2 * m) / sp.factorial(m) ** 2 for m in range(7))
    I1 = sum((k / 2) ** (2 * m + 1) / (sp.factorial(m) * sp.factorial(m + 1)) for m in range(7))
    P = (I1 / k) * (I0 - I1 / k - I1 ** 2 / I0)
    ser = sp.series(4 * P, k, 0, 6).removeO()
    out["B6_K2_series"] = {"4P_series": str(sp.nsimplify(ser)), "passed": sp.simplify(ser - (1 + k ** 4 / 64)) == 0}

    # (B7) multiharmonic norms: ||sdot||^2 ||s||^2 = pi^2 (sum k^2 A_k^2)(sum A_k^2)
    A1, A2, ph = sp.symbols("A1 A2 phi", real=True)
    sm = A1 * sp.sin(w * t) + A2 * sp.sin(2 * w * t + ph)
    n1 = sp.simplify(sp.integrate(sp.expand(sp.diff(sm, t) ** 2), (t, 0, T)))
    n2 = sp.simplify(sp.integrate(sp.expand(sm ** 2), (t, 0, T)))
    r = sp.simplify(n1 * n2 - sp.pi ** 2 * (A1 ** 2 + 4 * A2 ** 2) * (A1 ** 2 + A2 ** 2))
    out["B7_multiharmonic_norms"] = {"residual": str(r), "passed": r == 0}

    # (A1) Debye single channel: tan phi max = dM/(2 sqrt(MR MU)) at x = sqrt(MR/MU); Im max = dM/2 at x = 1
    x, MR, MU = sp.symbols("x M_R M_U", positive=True)
    dM = MU - MR
    M = MR + dM * sp.I * x / (1 + sp.I * x)
    ReM = sp.simplify(sp.re(sp.expand_complex(M))); ImM = sp.simplify(sp.im(sp.expand_complex(M)))
    tanp = sp.simplify(ImM / ReM)
    xs = sp.solve(sp.diff(tanp, x), x)
    tmax = sp.simplify(tanp.subs(x, xs[0]))
    out["A1_single_debye"] = {"Im": str(ImM), "Re": str(ReM), "argmax_tan": str(xs),
                              "tan_max": str(tmax),
                              "passed": sp.simplify(tmax - dM / (2 * sp.sqrt(MR * MU))) == 0
                              and sp.simplify(ImM.subs(x, 1) - dM / 2) == 0}

    # (A2) Cole-Cole disk: |z - 1/2| = 1/2 for z = i x/(1 + i x)
    z = sp.I * x / (1 + sp.I * x)
    r = sp.simplify(sp.Abs(sp.expand_complex(z - sp.Rational(1, 2))) ** 2 - sp.Rational(1, 4))
    out["A2_debye_circle"] = {"residual": str(r), "passed": r == 0}

    # (A3) tangent from origin to disk centre c = (MR+MU)/2 radius r = dM/2: tan = r/sqrt(c^2 - r^2)
    c = (MR + MU) / 2; rr = dM / 2
    r = sp.simplify(rr / sp.sqrt(c ** 2 - rr ** 2) - dM / (2 * sp.sqrt(MR * MU)))
    out["A3_tangent"] = {"residual": str(r), "passed": r == 0}

    # (A4) inertial counterexample: Im M(w0) = dM w0/Gam and KK sum rule (2/pi) int Im M / w = dM
    w0, Gm, W_ = sp.symbols("omega0 Gamma W", positive=True)
    ImIn = dM * w0 ** 2 * W_ * Gm / ((w0 ** 2 - W_ ** 2) ** 2 + W_ ** 2 * Gm ** 2)
    r1 = sp.simplify(ImIn.subs(W_, w0) - dM * w0 / Gm)
    kk = sp.integrate((ImIn / W_).subs({w0: 1, Gm: sp.Rational(1, 3)}), (W_, 0, sp.oo))
    out["A4_inertial"] = {"residual_peak": str(r1), "KK_integral_at_w0=1,Gam=1/3": str(sp.simplify(kk)),
                          "passed": r1 == 0 and sp.simplify(kk - sp.pi * dM / 2) == 0}

    # (A5) Cole-Cole at w tau = 1: Im[(i)^beta/(1+(i)^beta)] = tan(pi beta/4)/2
    be = sp.symbols("beta", positive=True)
    zc = sp.exp(sp.I * sp.pi * be / 2)
    expr = sp.im(sp.expand_complex(zc / (1 + zc)))
    vals = [float(expr.subs(be, bv) - sp.tan(sp.pi * bv / 4) / 2) for bv in [0.3, 1, 1.5, 1.9]]
    out["A5_cole_cole_peak"] = {"numeric_residuals": vals, "passed": max(abs(v_) for v_ in vals) < 1e-12}

    # (A6) non-reciprocal 2-channel: M - MR = i w (i w + 1)/((i w + 1)^2 + k^2); Im at w^2 = 1 + k^2 equals w/2
    kk_ = sp.symbols("k", positive=True)
    wv = sp.sqrt(1 + kk_ ** 2)
    Mn = sp.I * wv * (sp.I * wv + 1) / ((sp.I * wv + 1) ** 2 + kk_ ** 2)
    r = sp.simplify(sp.im(sp.expand_complex(Mn)) - wv / 2)
    out["A6_nonreciprocal"] = {"residual": str(r), "passed": r == 0}
    return out


def main():
    res = checks()
    for k_, v_ in res.items():
        print(k_, v_["passed"])
    save_json("bounds_sympy_checks.json", res, __file__, {})
    assert all(v_["passed"] for v_ in res.values())


if __name__ == "__main__":
    main()
