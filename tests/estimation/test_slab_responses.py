import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._slab_responses import _slab_responses


def test_responses():
    h = np.array([10.0, -20.0, 0.0, np.nan])
    G = 6.6743e-11
    unit = u.m / u.s**2
    derivative = 2 * np.pi * G * np.array([10, -20, 0, 0])
    kw = dict(
        gravitational_constant=G * u.m**3 / u.kg / u.s**2,
        density_responses={"shared": 2 * u.kg / u.m**3, "other": 3 * u.kg / u.m**3},
        existing={"shared": 2 * derivative * unit},
        missing=[False, False, False, True],
    )
    a = _slab_responses(h * u.m, restore=False, **kw)
    np.testing.assert_array_equal(a["shared"].magnitude, np.zeros(4))
    np.testing.assert_allclose(a["other"].magnitude, -3 * derivative, rtol=2e-15)
    b = _slab_responses(h * u.m, restore=True, **kw)
    np.testing.assert_allclose(b["shared"].magnitude, 4 * derivative, rtol=2e-15)
    eps = 1e-3
    fd = (2 * np.pi * G * 1000 * h[:3] - 2 * np.pi * G * (1000 + eps) * h[:3]) / eps
    np.testing.assert_allclose(fd, -derivative[:3], rtol=1e-9, atol=1e-16)
    assert np.dot(a["other"].magnitude, a["other"].magnitude) == pytest.approx(
        9 * np.dot(derivative, derivative), rel=2e-15, abs=0
    )


@pytest.mark.parametrize(
    "failure", ["height", "missing", "complex", "overflow", "underflow"]
)
def test_reject_ambiguous_or_unrepresentable_response(failure):
    height = u.Quantity([2.0], u.m)
    density = u.Quantity([3.0], u.kg / u.m**3)
    missing = [False]
    if failure == "height":
        height = u.Quantity(np.ma.array([1.0], mask=True), u.m)
    elif failure == "missing":
        missing = np.ma.array(missing, mask=True)
    elif failure == "complex":
        density = u.Quantity([3.0 + 2j], u.kg / u.m**3)
    elif failure == "overflow":
        height = u.Quantity([1e300], u.m)
        density = u.Quantity(1e35, u.kg / u.m**3)
    else:
        height = u.Quantity([1e-300], u.m)
        density = u.Quantity(1e-35, u.kg / u.m**3)
    with pytest.raises(ValueError):
        _slab_responses(
            height,
            gravitational_constant=6.6743e-11 * u.m**3 / u.kg / u.s**2,
            density_responses={"shared": density},
            existing={},
            missing=missing,
            restore=False,
        )


def test_preserve_representable_density_product():
    height = u.Quantity([1e-320, -1e-320], u.m)
    kw = dict(
        gravitational_constant=6.6743e-11 * u.m**3 / u.kg / u.s**2,
        existing={},
        missing=[False, False],
        restore=True,
    )
    density = 1e300 * u.kg / u.m**3
    result = _slab_responses(height, density_responses={"source": density}, **kw)
    expected = (height.magnitude * 1e300) * 2 * np.pi * 6.6743e-11
    np.testing.assert_allclose(result["source"].magnitude, expected, rtol=1e-15, atol=0)
    with pytest.raises(ValueError):
        _slab_responses(height, density_responses={None: density}, **kw)
