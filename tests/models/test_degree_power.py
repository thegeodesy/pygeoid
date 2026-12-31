import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._degree_power import _degree_power


def model(c, s):
    return GlobalGravityModel(
        name="synthetic",
        body="Earth",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        tide_system=None,
        coefficients=Harmonics(c, s),
    )


def test_powers():
    a = model([2, 3, -4, 0, 0, 0], [0, 0, 1, 0, 0, 0])
    p = _degree_power(a)
    np.testing.assert_array_equal(p.degree, [0, 1, 2])
    np.testing.assert_allclose(p.power, [4, 26, 0], rtol=2e-15)
    np.testing.assert_allclose(p.amplitude, np.sqrt([4, 26, 0]), rtol=2e-15)
    np.testing.assert_allclose(
        _degree_power(a.select(min_degree=1)).power, [26, 0], rtol=2e-15
    )
    np.testing.assert_allclose(
        _degree_power(model([2, 3, 4, 0, 0, 0], [0, 0, -1, 0, 0, 0])).power, p.power
    )


@pytest.mark.parametrize("value", [1e200, 1e-200])
def test_range(value):
    with pytest.raises(ValueError, match="Unrepresentable"):
        _degree_power(model([value], [0]))


def test_unsigned_band_labels():
    band = model([0, 1, 2], [0, 0, 3]).select(min_degree=np.uint64(1))
    labels = _degree_power(band).degree
    assert labels.dtype.kind in "iu"
    np.testing.assert_array_equal(labels, [1])
