"""Independent checks of the two-frequency inequality and the boundary of the K2 certificate."""
import json
from pathlib import Path

import numpy as np
import pytest
from via1.bounds import k2_arb as ka


@pytest.mark.parametrize("ratio", [1., 2., 3+2*np.sqrt(2), 6., 10., 1e4])
def test_joint_loss_sharp(ratio):
    h = np.log(ratio)/2
    ceiling = 1/np.cosh(h) if ratio <= 3+2*np.sqrt(2) else .5/np.tanh(h)
    def loss(x):
        z = 1j*np.exp(np.array([-h,h])[:,None]+x)
        return 2*(z/(1+z)).imag
    x = np.arccosh(max(1, np.sinh(h)))
    np.testing.assert_allclose(loss(np.array([-x,x])).mean(axis=1), ceiling, atol=1e-14, rtol=0)
    scan = loss(np.linspace(-16,16,10001))
    assert scan.mean(axis=0).max() <= ceiling + 1e-14
    if ratio == 10:
        assert ceiling == pytest.approx(11/18)


def test_k2_intersecting_cell():
    ka.set_prec(128)
    # 0.0025 is strictly inside [0.0024,0.0027].
    point = ka.K2_point_arb("1.6","0.05")
    result = ka.certify_box_arb(qlo="1.6", qhi="1.602", nq0=1, nz=300)
    archived = json.loads((Path(__file__).parents[1]/"results/rev4_math_k2_arb.json").read_text())
    for item in (result, archived["data"]["box"]):
        assert item["ok"]
        assert point < ka.arb(item["K2_upper_max_A_ge_Amin"]) < ka.arb("0.99951")
