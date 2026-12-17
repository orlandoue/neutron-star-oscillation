"""Two-channel transparent response, using stored rate derivatives and balance stencils.

Run after rev4_onsager and rev5_shift. The disk bound is conditional on a kinetic
sector limit, with no restriction on the ratio of the two positive rate scales.
"""
import csv
import json
import numpy as np
from numpy.polynomial import Polynomial
from ..provenance import RESULTS, save_csv
from .audit_shift import _key, H, N0
from .jacobian_semi import jacobian_semi
from .tables import get_matter

LIMIT = 0.03


def sector(M):
    S = (M + M.T) / 2
    np.linalg.cholesky(S)
    return abs(M[0, 1] - M[1, 0]) / (2 * np.sqrt(np.linalg.det(S)))


def disk(MU, a, b, G, limit):
    S = (G + G.T) / 2
    gamma = max(sector(G), limit)
    if not 0 <= limit <= gamma < 1:
        raise ValueError("sector outside disk theorem")
    p, q = np.linalg.solve(np.linalg.cholesky(S), np.column_stack([a, b])).T
    center = MU - p @ q / 2
    radius = np.linalg.norm(p) * np.linalg.norm(q) * (0.5 + gamma / (1 - gamma))
    if center <= radius:
        raise ValueError("disk touches imaginary axis")
    return center, radius, np.sqrt((center / radius)**2 - 1)


def peaks(MU, a, b, G, K):
    """All positive stationary points of Im M and Im M / Re M.

    Rescale frequency by sqrt(det(KG)) / n. The relaxation term is
    (jump + i w slope)/(1-w^2 + i w trace). Endpoints have zero loss.
    """
    scale = np.sqrt(np.linalg.det(K @ G))
    trace = np.trace(K @ G) / scale
    slope = a @ K @ b / scale
    jump = a @ np.linalg.solve(G, b)
    x = Polynomial([0., 1.])
    num = jump * trace - slope * (1 - x)
    den = (1 - x)**2 + trace**2 * x
    real = MU * den - jump * (1 - x) - x * slope * trace
    if trace <= 0 or real(0) <= 0 or any(t > 0 for t in real.roots() if np.isreal(t)):
        raise ValueError("unstable dynamics or vanishing storage modulus")

    def maximum(d):
        roots = ((num + 2*x*num.deriv()) * d - 2*x*num*d.deriv()).roots()
        return max([0.] + [np.sqrt(t.real)*num(t.real)/d(t.real) for t in roots
                           if abs(t.imag) < 1e-9 and t.real > 0])
    return maximum(den), maximum(real)


def coefficients(J, P, model, n, T):
    """Differentiate both target shifts, then eliminate temperature at fixed s."""
    J = J.copy()
    for i, key in enumerate(("muD_e", "muD_mu"), 2):
        def value(dn, dt):
            return P[_key(model, n*(1+dn), T*(1+dt))][key]
        J[i, 0] -= (value(H, 0) - value(-H, 0)) / (2*H*n)
        J[i, 1] -= (value(0, H) - value(0, -H)) / (2*H*T)
    D = J - np.outer(J[:, 1], J[1]) / J[1, 1]
    return n*D[0, 0], -D[0, 2:], n*D[2:, 0], -D[2:, 2:]


def read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def run(refine=False):
    points = "eos_rev5_shift_npemu_points.jsonl"
    shifts = "eos_rev5_shift_npemu.csv"
    rates = "eos_rev4_micro_onsager.csv"
    P = {p["key"]: p for p in map(json.loads, (RESULTS / points).read_text().splitlines())}
    rows, measured, states = [], [], {}
    data = read(shifts)
    for model in sorted({r["model"] for r in data}):
        group = [r for r in data if r["model"] == model]
        nn = N0 * np.array([float(r["n_n0"]) for r in group])
        TT = np.array([float(r["T"]) for r in group])
        Y = np.array([[float(r["Ye_shift"]), float(r["Ymu_shift"])] for r in group])
        jac = jacobian_semi(get_matter(model), nn, TT, Y)
        for J, n, T, row in zip(jac, nn, TT, group):
            args = coefficients(J, P, model, n, T)
            MU, a, b, G = args
            states[model, n/N0, T] = args
            jump = a @ np.linalg.solve(G, b)
            np.testing.assert_allclose([MU, jump], [float(row["MU_shift"]), float(row["dM_shift"])],
                                       rtol=1e-6, atol=1e-9)
            center, radius, Q = disk(*args, LIMIT)
            rows.append(dict(model=model, n_n0=n/N0, T=T, MU=MU, dM=jump, sector_G=sector(G),
                             center=center, radius=radius, relative_radius=2*radius/jump, Q_disk=Q))
    grid = "eos_kinetic_grid.csv"
    if refine:
        grid = "eos_kinetic_refine.csv"
    controls = read(rates)
    for r in controls + read(grid):
        key = (r["model"], float(r["n_n0"]), float(r["T"]))
        args = states[key]
        K = np.array([float(r[k]) for k in ("K_ee", "K_emu", "K_mue", "K_mumu")]).reshape(2, 2)
        S, A = (K+K.T)/2, (K-K.T)/2
        peak, loss = peaks(*args, K)
        base = peaks(*args, S)[0]
        MU, a, b, G = args
        jump = a @ np.linalg.solve(G, b)
        out = dict(model=key[0], n_n0=key[1], T=key[2], eps=float(r["eps"]), sector_K=sector(K),
                   peak=peak, peak_over_half=2*peak/jump, Q_direct=1/loss,
                   Q_over_reference=jump/(2*np.sqrt(MU*(MU-jump))*loss), change=peak/base-1)
        # Transfer (jump + slope*z)/(1 + trace*z + z^2), z=i*n*omega/sqrt(det(KG)).
        # A positive Debye spectrum needs real poles and a convex combination
        # of the two normalized relaxation times in the numerator.
        scale = np.sqrt(np.linalg.det(K @ G))
        trace = np.trace(K @ G)/scale
        slope = a @ K @ b / (scale*jump)
        out.update(trace=trace, slope=slope, pole_gap2=trace**2-4,
                   residue_test=slope*(trace-slope)-1)
        for x in (1., .1, .01):
            out[f"odd_{x}"] = (peaks(*args, S+x*A)[0]-peaks(*args, S-x*A)[0])/(2*x*base)
        measured.append(out)
    params = dict(limit=LIMIT, h=H, inputs=[points, shifts, rates, grid])
    if refine:
        save_csv("eos_kinetic_refined_peaks.csv", measured[len(controls):], __file__, params)
        return
    save_csv("eos_kinetic_disk.csv", rows, __file__, params)
    save_csv("eos_kinetic_response.csv", measured[:len(controls)], __file__, params)
    save_csv("eos_kinetic_peaks.csv", measured[len(controls):], __file__, params)
    print(min(rows, key=lambda r: r["Q_disk"]))
    print(max(rows, key=lambda r: r["relative_radius"]))


if __name__ == "__main__":
    import sys
    run("--refine" in sys.argv)
