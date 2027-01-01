from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel


def test_spectrum():
    a = GlobalGravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=10 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 3], [0, 0, 4]),
    )
    b = replace(a, coefficients=Harmonics([1, 0, 0], [0, 0, 0]))
    d = a.degree_spectrum(evaluation_radius=4 * u.m)
    assert d.power.tolist() == [1, 25]
    assert d.amplitude.tolist() == [1, 5]
    assert d.potential.m_as(u.m**2 / u.s**2).tolist() == [2.5, 6.25]
    with pytest.raises(ValueError):
        d.degree[0] = 3
    kw = dict(
        min_degree=0, max_degree=1, gm=a.gm, radius=a.radius, complete=(True, True)
    )
    result = a.difference_spectrum(b, **kw)
    assert result.difference.tolist() == [0, 25]
    assert np.isnan(result.correlation[1])
    np.testing.assert_array_equal(
        result.difference, b.difference_spectrum(a, **kw).difference
    )
    with pytest.raises(ValueError):
        a.difference_spectrum(b.select(max_degree=0), **kw)
    inverse = replace(a, coefficients=Harmonics([-1, 0, -3], [0, 0, -4]))
    opposite = a.difference_spectrum(inverse, evaluation_radius=4 * u.m, **kw)
    np.testing.assert_array_equal(opposite.correlation, [-1, -1])
    np.testing.assert_array_equal(opposite.difference, [4, 100])
    np.testing.assert_array_equal(opposite.radial.magnitude, [1.25, 6.25])
    with pytest.raises(ValueError):
        opposite.potential.magnitude[0] = 0
    adjacent = replace(
        a, coefficients=Harmonics([np.nextafter(1.0, 2.0), 0, 3], [0, 0, 4])
    )
    delta = adjacent.difference_spectrum(a, **kw)
    assert delta.difference[0] == np.spacing(1.0) ** 2
