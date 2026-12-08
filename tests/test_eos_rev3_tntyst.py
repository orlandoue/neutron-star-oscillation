"""TNTYST CompOSE T=0 table (not in the repo): skipped unless VIA1_TNTYST_DIR points to the folder with T0/."""
import os
from pathlib import Path
import numpy as np
import pytest

BASE = os.environ.get("VIA1_TNTYST_DIR", "")
pytestmark = pytest.mark.skipif(not (BASE and (Path(BASE) / "T0" / "eos.thermo").exists()),
                                reason="TNTYST CompOSE table not available")


@pytest.fixture(scope="module")
def m():
    from via1.eos.rev3_tntyst_table import TNTYSTCold
    return TNTYSTCold(BASE)


def test_saturation_like(m):
    # beta-equilibrium proton fraction and pressure at 0.16 fm^-3 are physical
    o = m.moduli(0.16)
    assert 0.03 < o["Y"][0] < 0.06
    assert 0 < o["P"] < 10


def test_three_methods_agree_where_dM_resolvable(m):
    # at 3 n_sat Delta M is resolvable: Schur, Harris A^2/B and the Y_eq-slope estimate agree within 5 %
    n = 0.45
    o = m.moduli(n, rel=0.05)
    yp = float(m.equilibrium_T(n * 1.1)[0]); ym = float(m.equilibrium_T(n * 0.9)[0])
    slope = (yp - ym) / 0.2
    dM_slope = n ** 2 * abs(float(np.atleast_2d(o["B"])[0, 0])) * slope ** 2
    assert abs(o["dM_AB"] / o["dM"] - 1) < 0.05
    assert abs(dM_slope / o["dM"] - 1) < 0.05


def test_far_below_CR(m):
    # decisive comparison: TNTYST Delta M at 2 n_sat (0.30 fm^-3) is < 1 % of the C&R PRL low value 3.14
    from via1.eos.constants import dM_from_zeta_cgs
    o = m.moduli(0.30, rel=0.05)
    assert o["dM"] < 0.01 * float(dM_from_zeta_cgs(0.4e30))
