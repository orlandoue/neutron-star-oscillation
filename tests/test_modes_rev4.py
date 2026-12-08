"""unified vs glued CompOSE tables, full-GR eigenfunction in the bar estimate,
rotational estimate of F_c."""
import csv

import numpy as np
import pytest

from via1.eos.tables import cold_table
from via1.modes.core import PolytropeEoS, MSUN_KM
from via1.modes.fast import make_star
from via1.modes.fullgr import FullGRPolar, find_fmode
from via1.modes.run_dissipative_realistic import load_eos, star_nc, find_mmax, nc_for_mass
from via1.modes.unified import unified_cold_table, load_unified, N_BRIDGE
from via1.modes.rotation_fc import fK_kHz, ratio, A_U, A_S
from via1.provenance import RESULTS


# ---------------------------------------------------------------- unified table
@pytest.mark.parametrize("model", ["DD2_tab", "SFHo_tab"])
def test_unified_table_consistency(model):
    t = unified_cold_table(model)
    core = cold_table(model, crust=False)
    n, P, e = t["n"], t["P"], t["eps"]
    assert np.all(np.diff(n) > 0) and np.all(np.diff(P) > 0) and np.all(np.diff(e) > 0)
    # every cached CompOSE point is kept unchanged
    k = t["region"] == 1
    assert np.array_equal(n[k], core["n"]) and np.array_equal(P[k], core["P"])
    # bridge: first law d eps/dn = (eps+P)/n, Delta M = 0, pressure continuous at both ends
    b = t["region"] == 2
    nb, Pb, eb = n[b], P[b], e[b]
    lhs = np.diff(eb) / np.diff(nb)
    rhs = 0.5 * ((eb[1:] + Pb[1:]) / nb[1:] + (eb[:-1] + Pb[:-1]) / nb[:-1])
    assert np.max(np.abs(lhs / rhs - 1)) < 2e-3
    assert np.all(t["dM"][t["region"] != 1] == 0)
    assert nb[0] == pytest.approx(N_BRIDGE, rel=1e-9)
    # residual energy-density mismatch at the junction is below 1 %
    assert abs(t["junction_eps_jump_rel"]) < 1e-2


def test_unified_vs_glued_fmode():
    """Same CompOSE model, two crust treatments: f-mode frequency and F_c agree to a few per cent."""
    out = {}
    for lab, (t, eos) in (("g", load_eos("DD2_tab")), ("u", load_unified("DD2_tab"))):
        ncm, _ = find_mmax(t, eos)
        st = star_nc(t, eos, nc_for_mass(t, eos, 1.4, ncm), 1001)
        p = FullGRPolar(st)
        w, res = find_fmode(p, "R")
        I = p.mode_integrals(w, None, "R")
        out[lab] = (w, I["Fc"], st.R)
        assert res < 1e-8
    assert abs(out["u"][0].real / out["g"][0].real - 1) < 5e-3
    assert abs(out["u"][1] / out["g"][1] - 1) < 0.1
    assert abs(out["u"][2] / out["g"][2] - 1) < 5e-3


def test_rev4_table_results():
    """Persisted survey: physical set Q_min and glue artifact, read back from results/."""
    p = RESULTS / "fullgr_rev4_modes.csv"
    if not p.exists():
        pytest.skip("run python -m via1.modes.run_rev4_fullgr_table first")
    rows = list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
    phys = [r for r in rows if r["set"] == "physical"]
    assert {r["model"] for r in phys} >= {"SLy4", "DD2", "FSU2", "NL3", "SFHo_tab", "DD2_tab"}
    assert "SLy4_L106" not in {r["model"] for r in phys}
    for r in rows:
        if r["model"].endswith("_tab"):
            assert abs(float(r["dev_Chan14"])) < 5e-3          # universal relation still reproduced
    for r in phys:
        assert 1.1 < float(r["R_E"]) < 1.4


# ---------------------------------------------------------------- full-GR eigenfunction in the bar estimate
@pytest.fixture(scope="module")
def gr_bench():
    from via1.remnant.bar_fullgr import fmode_gr, compression_fraction
    eos = PolytropeEoS(K=100 * MSUN_KM**2, Gamma=2, dM_frac=0.05)
    st = make_star(eos, eos.K * (1.28e-3 / MSUN_KM**2) ** 2, npts=2001)
    return st, fmode_gr(st), compression_fraction


def test_gr_theta_normalisation(gr_bench):
    """theta in the bar module is the LD comoving compression -Delta P/M_U, and F_c built from it equals the
    full-GR module's own frozen-modulus compressional fraction (same weights, K_fl)."""
    st, fg, cf = gr_bench
    p = FullGRPolar(st)
    w, _ = find_fmode(p, "U")
    ef = p.eigenfunction(w, "U")
    I = p.mode_integrals(w, ef, "U")
    Fc, _ = cf(fg)
    assert Fc == pytest.approx(I["Fc_M"], rel=2e-3)
    # theta = -Delta P / M with Delta P = -r^l e^{-nu/2} X
    DP = -ef["r"] ** 2 * np.exp(-p.bg.nu[ef["nodes"]] / 2) * ef["X"]
    assert np.allclose(ef["theta"], -DP / ef["M"])
    # amplitude independence of F_c
    fg2 = {k: (2.7 * v if k in ("xr", "V", "Dn_lag", "dn_eul", "deps") else v) for k, v in fg.items()}
    assert cf(fg2)[0] == pytest.approx(Fc, rel=1e-12)
    assert fg["im_frac"] < 1e-3


def test_gr_vs_cowling_compression(gr_bench):
    """Full GR: the f-mode is less compressive than in relativistic Cowling (benchmark polytrope)."""
    from via1.remnant.bar_compression import fmode
    st, fg, cf = gr_bench
    fc = fmode(st)
    assert cf(fg)[0] < cf(fc)[0]
    assert fg["f_kHz"] == pytest.approx(1.5783, rel=2e-3)


def test_bar_cowling_limit_reproduces_appendix():
    """The Cowling branch of bar_fullgr reproduces the published App. D numbers (remnant_audit_bar.csv)."""
    p = RESULTS / "remnant_rev4_modes_bar_GR.csv"
    if not p.exists():
        pytest.skip("run python -m via1.remnant.bar_fullgr first")
    new = list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
    old = list(csv.DictReader(l for l in open(RESULTS / "remnant_audit_bar.csv") if not l.startswith("#")))
    key = lambda r: (r["model"], round(float(r["M"]), 3), r["law"], r["Omax_kHz"], r["Op_over_Omax"], r["dM_profile"],
                     r["amplitude"])
    od = {key(r): float(r["LGW_over_Edot"]) for r in old}
    n = 0
    for r in new:
        k = key(r)
        if k in od:
            assert float(r["LGW_over_Edot_Cow"]) == pytest.approx(od[k], rel=1e-9)
            n += 1
    assert n > 500
    phys = [float(r["LGW_over_Edot_GR"]) for r in new if r["set"] == "physical" and r["amplitude"] == "Lagrangian" and r["dM_profile"] == "cold"]
    physc = [float(r["LGW_over_Edot_Cow"]) for r in new if r["set"] == "physical" and r["amplitude"] == "Lagrangian" and r["dM_profile"] == "cold"]
    assert min(physc) == pytest.approx(5.12, abs=0.01)
    assert min(phys) > min(physc)


# ---------------------------------------------------------------- rotation
def test_rotation_fits():
    assert fK_kHz(1.4, 10.0) == pytest.approx(1.716 - 0.189)
    assert ratio(A_U, 0.0) == 1.0 and ratio(A_S, 1.0) == pytest.approx(1 - 0.235 - 0.358)
