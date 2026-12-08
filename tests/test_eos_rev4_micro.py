"""TNTYST npe mu, sub-saturation script, EoS table.
Table-dependent tests are skipped unless VIA1_TNTYST_DIR / VIA1_COMPOSE_DIR point to the CompOSE tables."""
import os
from pathlib import Path
import numpy as np
import pytest

TDIR = os.environ.get("VIA1_TNTYST_DIR", "")
HAVE_T0 = bool(TDIR and (Path(TDIR) / "T0" / "eos.thermo").exists())
HAVE_3D = bool(TDIR and (Path(TDIR) / "3D" / "eos.thermo").exists())
needs_T0 = pytest.mark.skipif(not HAVE_T0, reason="TNTYST T0 table not available")
needs_3D = pytest.mark.skipif(not HAVE_3D, reason="TNTYST 3D table not available")


def test_electron_gas_closed_form_matches_fermi_module():
    from via1.eos.rev4_tntyst_npemu import electrons_T0
    from via1.eos.fermi import rfg
    from via1.eos.constants import HBARC, ME
    for ne in (1e-4, 3e-3, 0.03):
        el = electrons_T0(np.array(ne), hbarc=HBARC)
        r = rfg(el["mu"], np.array(ME), np.array(0.0))
        assert abs(float(r["n"]) / ne - 1) < 1e-10
        assert abs(float(r["P"]) / float(el["P"]) - 1) < 1e-10
        assert abs(float(r["eps"]) / float(el["e"]) - 1) < 1e-10


@needs_T0
def test_table_electrons_are_ideal_gas():
    from via1.eos.rev4_tntyst_npemu import check_electrons
    c = check_electrons(TDIR)
    assert c["mue_rel_max"] < 1e-9                     # with hbar c = 197.33
    assert abs(c["mue_rel_repo_hbarc_mean"] - (197.33 / 197.3269804 - 1)) < 1e-8
    assert c["euler_baryon_max"] < 1e-3


@pytest.fixture(scope="module")
def mm():
    from via1.eos.rev4_tntyst_npemu import TNTYSTnpemu
    return TNTYSTnpemu("npemu", base=TDIR), TNTYSTnpemu("npe", base=TDIR)


@needs_T0
def test_npe_limit_reproduces_rev3(mm):
    from via1.eos.rev3_tntyst_table import TNTYSTCold
    _, me = mm
    o = me.moduli(0.30, rel=0.01)
    o3 = TNTYSTCold(TDIR).moduli(0.30, rel=0.05)
    assert abs(o["Y"][0] - 0.0407) < 5e-4 and abs(o["Y"][0] - o3["Y"][0]) < 1e-4
    assert abs(o["dM"]) < 0.01 and abs(o3["dM"]) < 0.01


@needs_T0
def test_npemu_beta_equilibrium_and_methods(mm):
    m, _ = mm
    n = 0.30
    o = m.moduli(n, rel=0.01)
    st = m.state(n, 0.0, o["Y"])
    assert np.all(np.abs(st["dmu"]) < 1e-6)            # mu_n - mu_p = mu_e = mu_mu
    assert 0.005 < o["Y"][1] < 0.02                     # muons present at 2 n_sat
    assert 0.05 < o["dM"] < 0.2
    assert abs(o["dM_AB"] / o["dM"] - 1) < 0.03         # a^T G^-1 a = A^T |B|^-1 A
    MU, MR, dMp = m.path(n, 0.01)
    assert abs(dMp / o["dM"] - 1) < 1e-3


@needs_T0
def test_summary_bound_and_ratios():
    import json
    from via1.provenance import RESULTS
    p = RESULTS / "eos_rev4_micro_tntyst_npemu_summary.json"
    if not p.exists():
        pytest.skip("summary not produced yet")
    d = json.loads(p.read_text())["data"]
    b = d["bound_all"]["npemu_nsat0.15_x2.0"]; c = d["central"]["npemu_nsat0.15_x2.0"]["dM"]
    assert c <= b < 0.15
    t = d["table1"]["npemu"]["bound_all"]
    assert t["low"]["ratio"] > 20 and t["medium"]["ratio"] > 50 and t["high"]["ratio"] > 130


@needs_3D
def test_subsat_runs_on_tntyst():
    from via1.eos.compose import CompOSEMatter
    from via1.eos.rev4_subsat import point, compo_fractions, boundary
    m = CompOSEMatter("3D", "npe", base=TDIR); m.jac = "fd"
    r = point(m, 0.15, 5.0)
    assert 0 < r["dM_over_MR"] < 0.05 and r["rel_spread"] < 0.1
    c = compo_fractions(Path(TDIR) / "3D")
    k = int(np.argmin(np.abs(c["T"] - 1.0)))
    br, nu = boundary(m, c, k, float(c["T"][k]))
    assert all(abs(x["sum_check"] - 1) < 1e-3 for x in br)
    assert 0.05 < nu < 0.12                             # nuclei dissolve below saturation at T = 1 MeV


def test_eos_table_generation(tmp_path, monkeypatch):
    from via1.eos import rev4_eos_table as t
    out, tex = t.build(write=False)   # must not touch results/ or paper/
    assert len(out) == 13 and sum(not d["stress"] for d in out) == 11
    assert all(d["Mmax"] >= 2.0 for d in out)
    assert "\\label{tab:eos}" in tex and tex.count("\\\\\n") >= 14
    assert {d["model"] for d in out if d["flag_R14"]} == {"NL3", "NL3wr_0.03", "FSU2", "SLy4_L106"}
