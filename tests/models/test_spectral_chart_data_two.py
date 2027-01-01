from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._chart_series import _chart_pair


def test_aligned_pair():
    # Triangular rows n=0..4; zonal and sectorial terms at 2 and 4.
    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(
            [2, 0, 0, 4, 0, 4, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3],
        ),
    )
    b = replace(
        a,
        name="B",
        coefficients=Harmonics(
            [2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0],
            [0] * 15,
        ),
    )
    kw = dict(degrees=(0, 2, 3, 4), radius=4 * u.m, excluded=(2,), complete=True)
    c = _chart_pair(a, b, {2: 1, 4: 1}, **kw)
    # Independent analytic norms 2,0,5,0,3 and 2,0,0,0,4.
    # Transfers GM/r * (R/r)**n, derivative magnitude (n+1)/r.
    transfer = np.array([2, 1, 0.5, 0.25, 0.125])
    ap = transfer * [2, 0, 5, 0, 3]
    bp = transfer * [2, 0, 0, 0, 4]
    radial = np.arange(1, 6) / 4
    for actual, expected, unit in (
        (c.left_potential, ap, u.m**2 / u.s**2),
        (c.right_potential, bp, u.m**2 / u.s**2),
        (c.left_radial, ap * radial, u.m / u.s**2),
        (c.right_radial, bp * radial, u.m / u.s**2),
        (c.potential_residual, ap - bp, u.m**2 / u.s**2),
        (c.radial_residual, (ap - bp) * radial, u.m / u.s**2),
    ):
        np.testing.assert_allclose(
            actual.to(unit).magnitude, expected, rtol=2e-15, atol=0
        )
    np.testing.assert_array_equal(c.degree, range(5))
    np.testing.assert_array_equal(c.zonal_residual, [0, 0, 3, 0, -4])
    np.testing.assert_allclose(
        c.difference_power, [0, 0, 25, 0, 25], rtol=2e-15, atol=0
    )
    np.testing.assert_array_equal(c.selected, [True, False, True, True, True])
    np.testing.assert_array_equal(c.displayed, [True, False, False, True, True])
    with pytest.raises(ValueError):
        _chart_pair(a, replace(b, frame="G"), {}, **kw)
    with pytest.raises(ValueError):
        _chart_pair(a, b, {}, **(kw | {"excluded": (1,)}))
    with pytest.raises(ValueError):
        _chart_pair(a, b, {}, **(kw | {"complete": False}))
