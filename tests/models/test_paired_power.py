from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._paired_power import _paired_power


def test_pair():
    a = GlobalGravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 2, 3, 0, 0, 0], [0, 0, 4, 0, 0, 0]),
    )
    b = replace(
        a,
        coefficients=Harmonics(
            [np.nextafter(1.0, 2.0), -2, -3, 0, 0, 0], [0, 0, -4, 0, 0, 0]
        ),
    )
    _, _, c, d, r = _paired_power(a, b, complete=True)
    np.testing.assert_allclose(c, [np.nextafter(1.0, 2.0), -29, 0], rtol=2e-15)
    np.testing.assert_allclose(d, [2.0**-104, 116, 0], rtol=2e-15, atol=0)
    np.testing.assert_allclose(r[:2], [1, -1], atol=2e-15)
    assert np.isnan(r[2])
    np.testing.assert_allclose(_paired_power(b, a, complete=True)[3], d)
    with pytest.raises(ValueError):
        _paired_power(a, replace(b, frame=None), complete=True)


def test_signed_cross_power_after_cancellation():
    a = GlobalGravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 1e150, 1], [0, 0, 1e150]),
    )
    b = replace(a, coefficients=Harmonics([1, 1e150, 1], [0, 0, -1e150]))
    # The large cosine and sine products cancel exactly.
    for first, second in ((a, b), (b, a)):
        _, _, cross, _, corr = _paired_power(first, second, complete=True)
        assert cross[1] == 1
        np.testing.assert_allclose(corr[1], 5e-301, rtol=2e-15, atol=0)


def test_subnormal_cross_power_of_identical_fields():
    model = GlobalGravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 1e-162, 1e-162], [0, 0, 1e-162]),
    )
    a, _, cross, _, corr = _paired_power(model, model, complete=True)
    assert cross[1] == a.power[1] > 0
    np.testing.assert_allclose(corr[1], 1, rtol=0, atol=5e-16)
