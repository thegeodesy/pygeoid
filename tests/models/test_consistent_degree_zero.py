from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._degree_zero import _consistent_degree_zero


@pytest.mark.parametrize("c", [0.0, 1.0, np.nextafter(1.0, 2.0)])
def test_contributions(c):
    gm = 4e14
    p = u.m**2 / u.s**2
    model = GravityModel(
        name="S",
        body="Earth",
        tide_system=None,
        gm=gm * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        coefficients=Harmonics([c], [0]),
    )
    expected = float((Fraction(gm) * Fraction(c) - Fraction(gm)) / Fraction(6e6))
    result = _consistent_degree_zero(
        model,
        model.gm,
        model.radius,
        w0=expected * p,
        u0=0 * p,
        gamma=10 * u.m / u.s**2,
    )
    assert result.c00 == c
    assert result.physical_potential.m_as(p) == expected
    assert result.w0_minus_u0.m_as(p) == expected
    assert result.height.m_as(u.m) == 0
