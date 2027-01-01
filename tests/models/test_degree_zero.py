from decimal import Decimal, localcontext

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._degree_zero import _degree_zero


def test_cancellation():
    gm = 3.986e14
    c = np.nextafter(1.0, 2.0)
    ref = gm * c
    model = GlobalGravityModel(
        name="S",
        body="Earth",
        gm=gm * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        tide_system=None,
        coefficients=Harmonics([c, 0, 0], [0, 0, 0]),
    )
    radii = np.array([6e6, 7e6, 1e100])
    with localcontext() as ctx:
        ctx.prec = 100
        exact = Decimal(gm) * Decimal(float(c)) - Decimal(ref)
        expected = [float(exact / Decimal(float(r))) for r in radii]
    np.testing.assert_array_equal(
        _degree_zero(model, ref * u.m**3 / u.s**2, radii * u.m).magnitude, expected
    )
    assert all(x != 0 for x in expected)
    with pytest.raises(ValueError, match="excluded"):
        _degree_zero(model.select(min_degree=1), ref * u.m**3 / u.s**2, 6e6 * u.m)
    with pytest.raises(ValueError, match="positive"):
        _degree_zero(model, ref * u.m**3 / u.s**2, 0 * u.m)
