"""rotating relativistic-Cowling f-mode (rev6_rotation_eigen.py).
Omega -> 0 limit, (m, Omega) -> (-m, -Omega) symmetry, truncation convergence, self-adjointness of the angular
operators, frame dragging, and consistency of the stored results."""
import csv
import json

import numpy as np
import pytest

from via1.modes.fast import Background
from via1.modes.rev6_rotation_eigen import (Angular, RotCowling, build_star, hartle_varpi, kHz_to_kminv,
                                             omega0_cowling, physical_rows, track)
from via1.provenance import RESULTS


@pytest.fixture(scope="module")
def fsu2():
    r = [r for r in physical_rows() if r["model"] == "FSU2" and r["target"] == "1.4"][0]
    st = build_star("FSU2", float(r["nc_fm3"]))
    w0, c = omega0_cowling(st)
    return r, st, w0, c


def test_angular_operators_selfadjoint():
    a = Angular(2, 3)
    assert np.allclose(a.G_I, np.diag(np.r_[a.L, a.LA]), atol=1e-12)          # inertia: l(l+1)
    assert np.abs(a.G_C + a.G_C.conj().T).max() < 1e-12                          # i G_C Hermitian
    assert np.abs(a.G_Ar - a.S_Phi.conj().T).max() < 1e-12                       # A-coupling symmetric
    assert np.abs(a.G_Pk - a.S_Phi.conj().T).max() < 1e-12                       # k-terms symmetric


def test_omega0_limit_reproduces_stored_cowling(fsu2):
    r, st, w0, c = fsu2
    pr = RotCowling(st, m=2, nP=2)
    s, _ = pr.root(w0)
    I = pr.integrals(s.real)
    assert s.real / w0 - 1 == pytest.approx(0, abs=1e-10)
    assert I["Fc"] / float(r["Fc_Cow"]) - 1 == pytest.approx(0, abs=1e-6)
    assert I["B"] / float(r["B_Cow"]) - 1 == pytest.approx(0, abs=1e-6)
    assert I["K_axial_share"] < 1e-20


def test_symmetry_m_and_Omega_reversed(fsu2):
    r, st, w0, c = fsu2
    path = (0.0, 0.1, 0.2)
    a = track(st, 2, path, nP=2, w0=w0, want_damping=False)[-1]
    b = track(st, -2, tuple(-f for f in path), nP=2, w0=w0, want_damping=False)[-1]
    assert b["sigma"] / a["sigma"] - 1 == pytest.approx(0, abs=1e-9)
    assert b["Fc"] / a["Fc"] - 1 == pytest.approx(0, abs=1e-6)
    assert abs(a["sigma_imag_residual"]) < 1e-12 * a["sigma"]                  # real eigenvalue (self-adjoint)


def test_truncation_convergence(fsu2):
    r, st, w0, c = fsu2
    path = (0.0, 0.1, 0.2, 0.3)
    out = {nP: track(st, 2, path, nP=nP, w0=w0, want_damping=False)[-1] for nP in (2, 3)}
    assert out[3]["sigma"] / out[2]["sigma"] - 1 == pytest.approx(0, abs=1e-4)
    assert out[3]["Fc"] / out[2]["Fc"] - 1 == pytest.approx(0, abs=2e-2)
    assert out[3]["sigma"] < w0                                                   # prograde: comoving freq. lowered


def test_hartle_frame_dragging(fsu2):
    r, st, w0, c = fsu2
    bg = Background(st)
    Om = kHz_to_kminv(0.5)
    vp, dvp, J = hartle_varpi(bg, Om)
    R = bg.r[-1]
    assert vp[-1] + R * dvp[-1] / 3 == pytest.approx(Om, rel=1e-12)
    assert Om - vp[-1] == pytest.approx(2 * J / R**3, rel=1e-10)                 # exterior omega = 2J/r^3
    assert np.all(np.diff(vp) >= 0) and 0 < vp[0] < vp[-1] < Om                   # dragging strongest at centre


def _summary():
    p = RESULTS / "modes_rev6_rotation_summary.json"
    if not p.exists():
        pytest.skip("production results not present")
    return json.load(open(p))["data"]["summary"]


def test_stored_results_consistent():
    s = _summary()
    g = s["global"]
    assert g["max_Bresp0_over_B0_dev"] < 2e-3          # damping response = variational bound at Omega = 0 (Richardson error)
    assert g["Qmin_global_over_factor_max_rounded_down"] <= g["Qmin_global_over_factor_max"]
    assert g["Qmin_rot_min_any_rounded_down"] <= g["Qmin_rot_min_any"]
    rows = list(csv.DictReader(l for l in open(RESULTS / "modes_rev6_rotation.csv") if not l.startswith("#")))
    for x in rows:
        assert float(x["factor_used"]) >= max(float(x["Fc_factor"]), float(x["Bresp_factor_comoving"])) * (1 - 1e-12)
        assert float(x["Qmin_rot"]) == pytest.approx(float(x["Qmin_GR0"]) / float(x["factor_used"]), rel=1e-12)
