import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._degree_amplitude import _degree_amplitude


def test_amplitude():
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        tide_system=None,
        coefficients=Harmonics([1, 2, 0, 3, 0, 0], [0] * 6),
    )
    n, p, g, v, dr = _degree_amplitude(m, 4 * u.m)
    np.testing.assert_array_equal(n, [0, 1, 2])
    np.testing.assert_array_equal(p.magnitude, [1, 1, 0.75])
    np.testing.assert_array_equal(g.magnitude, [0.25, 0.5, 0.5625])
    assert (dr.magnitude < 0).all()
    x, w = np.polynomial.legendre.leggauss(4)
    z = np.sqrt(5) * (3 * x * x - 1) / 2
    assert np.sqrt(np.dot(w, (0.75 * z) ** 2) / 2) == pytest.approx(0.75)
    assert _degree_amplitude(m.select(min_degree=1), 4 * u.m)[0].tolist() == [1, 2]
    with pytest.raises(ValueError):
        _degree_amplitude(m, 1 * u.m)


def test_recoverable_radial_power_underflow():
    # GM/r = 1e300 and (R/r)**66 = 1e-330 give a representable product.
    size = 67 * 68 // 2
    c = np.zeros(size)
    c[-1] = 1
    model = GlobalGravityModel(
        name="M",
        body="Earth",
        tide_system=None,
        gm=1e305 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics(c, c * 0),
    )
    n, p, g, _, _ = _degree_amplitude(model, 1e5 * u.m)
    assert n[-1] == 66
    np.testing.assert_allclose(p.magnitude[-1], 1e-30, rtol=1e-15, atol=0)
    np.testing.assert_allclose(g.magnitude[-1], 6.7e-34, rtol=1e-15, atol=0)
