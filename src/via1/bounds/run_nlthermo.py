"""Phase 2.2 / E2: nonlinear thermodynamics.

Free energy (dimensionless, G = 1 at equilibrium):  f = f0(s) + Phi(y - y_eq(s)),  Phi(u) = u^2/2 + c u^4/4,
so mu = u + c u^3 (variable chemical stiffness d mu/dy = 1 + 3 c u^2 when c != 0),
y_eq(s) = s + beta s^2 (nonlinear equilibrium path; finite-strain / nonlinear EoS), s = sin theta.
Rates  dy/dtheta = -gamma F(mu).  Work W = oint p ds = -oint mu dy = -oint mu(u) y_eq'(theta) dtheta.
Compared with: linear reference (pi/2) dM(0) [dM(s) = y_eq'(s)^2 (1 at s=0)], the proven bound of
Prop. E2(b) (valid for c = 0):  (1/2) ||y_eq - mean|| ||y_eq'||, its Wirtinger relaxation
(1/2) oint dM(s) s'^2, and the area-between-frozen-adiabats bound (valid for all c).
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_nlthermo
Output: results/bounds_nlthermo.csv
"""
from __future__ import annotations

import numpy as np

from via1.provenance import save_csv
from via1.bounds.collocation import periodic_orbit_colloc
from via1.bounds.rate_laws import murca

N = 1500
TH = np.arange(N) * 2 * np.pi / N
H = 2 * np.pi / N


def run_case(beta, c, F, lg=np.linspace(-3, 3, 61)):
    ys = lambda th: np.sin(th) + beta * np.sin(th) ** 2
    yd = lambda th: np.cos(th) * (1 + 2 * beta * np.sin(th))
    g = 10.0 ** lg
    mu = lambda u: u + c * u ** 3
    R = lambda u, th: g[:, None] * F(mu(u))
    res = periodic_orbit_colloc(R, ys, yd, N=N, batch_shape=g.shape)
    u = res["u"]
    W = -H * np.sum(mu(u) * yd(TH)[None, :], axis=1)
    ok = res["resid"] < 1e-9
    W = np.where(ok, W, -np.inf)
    i = int(np.argmax(W))
    # bounds
    y = ys(TH); ydv = yd(TH)
    sphere = 0.5 * np.sqrt(H * np.sum((y - y.mean()) ** 2) * H * np.sum(ydv ** 2))
    wirt = 0.5 * H * np.sum(ydv ** 2)
    # area bound: p(s,y) = f0'(s) - y_eq'(s) mu(y - y_eq(s));  y in [min y_eq, max y_eq]
    s = np.linspace(-1, 1, 4001)
    ye = s + beta * s ** 2; ype = 1 + 2 * beta * s
    yp, ym = ye.max(), ye.min()
    dp = np.abs(ype * (mu(yp - ye) - mu(ym - ye)))
    area = float(np.trapezoid(dp, s))
    return {"beta": beta, "c": c, "W_max": float(W[i]), "gamma_at_max": float(g[i]),
            "ratio_to_lin_ref": float(W[i] / (np.pi / 2)), "sphere_bound_E2b": float(sphere),
            "ratio_to_E2b": float(W[i] / sphere), "wirtinger_dM_avg_bound": float(wirt),
            "area_bound": area, "ratio_to_area": float(W[i] / area), "n_converged": int(ok.sum())}


def main():
    rows = []
    for law_name, F in [("linear", lambda x: x), ("mUrca lam=10", lambda x: murca(10 * x) / 10),
                        ("x+x^3 lam=3", lambda x: (3 * x + (3 * x) ** 3) / 3)]:
        for beta in [0.0, 0.2, 0.5]:
            for c in [0.0, -0.05, 1.0, 10.0]:
                r = run_case(beta, c, F); r["law"] = law_name
                rows.append(r); print(r, flush=True)
    save_csv("bounds_nlthermo.csv", rows, __file__, {"N": N, "gamma_grid": "10^[-3,3], 61 pts"})


if __name__ == "__main__":
    main()
