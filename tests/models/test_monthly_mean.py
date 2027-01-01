import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._monthly_mean import _monthly_mean


def test_mean():
    kw = dict(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
    )
    a = GlobalGravityModel(**kw, coefficients=Harmonics([1], [0]))
    b = GlobalGravityModel(**kw, coefficients=Harmonics([3], [0]))
    rows = [("Jan", a, 1), ("Feb", None, 0), ("Mar", b, 3)]
    ids, w, r, d, q = _monthly_mean(rows, gap_policy="skip")
    assert ids == ("Jan", "Mar") and r.coefficients.cosine[0] == 2.5
    assert d[0][1].coefficients.cosine[0] == -1.5 and d[1][1] is None
    np.testing.assert_array_equal(q[0], [0.75, -0.75])
    assert r.source is None
    with pytest.raises(ValueError):
        _monthly_mean(rows, gap_policy="reject")


def test_common_offset_and_small_differences():
    def build(x):
        return GlobalGravityModel(
            name="X",
            body="Earth",
            frame="F",
            tide_system="zero-tide",
            gm=4 * u.m**3 / u.s**2,
            radius=2 * u.m,
            coefficients=Harmonics([1, x, 0], [0] * 3),
        )

    x = 1e-3
    step = np.spacing(x)
    rows = [("a", build(x), 1), ("b", build(x + step), 2)]
    for order in (rows, rows[::-1]):
        ids, weights, _, diffs, signed = _monthly_mean(order, gap_policy="reject")
        a = dict(diffs)["a"].coefficients.cosine
        np.testing.assert_array_equal(a, [0, -2 * step / 3, 0])
        assert all(sum(q) == 0 for q in signed)
    with pytest.raises(ValueError):
        _monthly_mean([("a", build(x), True)], gap_policy="reject")
