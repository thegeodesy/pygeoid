import numpy as np
import pytest
from thegeodesy import u

from pygeoid.reductions._topographic_slab import _topographic_slab


def test_slab():
    G = 6.6743e-11
    kw = dict(
        land_density=2670 * u.kg / u.m**3,
        submerged_density=1645 * u.kg / u.m**3,
        gravitational_constant=G * u.m**3 / u.kg / u.s**2,
        mask=[False] * 3,
    )
    h = np.array([100.0, -200.0, 0.0]) * u.m
    a = np.ones(3) * u.m / u.s**2
    r, valid = _topographic_slab(a, h, restore=False, **kw)
    expected = 1 - 2 * np.pi * G * np.array([267000, -329000, 0])
    np.testing.assert_allclose(r.nominal.magnitude, expected, atol=2e-16)
    back, _ = _topographic_slab(r, h, restore=True, **kw)
    np.testing.assert_allclose(back.nominal.magnitude, np.ones(3), atol=2e-16)
    assert valid.all()
    with pytest.raises(ValueError, match="Incompatible"):
        _topographic_slab(a, 0 * u.m, restore=False, **kw)


def test_signed_height_response():
    from thegeodesy.metrology import Quantity

    G = 6.6743e-11
    kw = dict(
        land_density=2670 * u.kg / u.m**3,
        submerged_density=1645 * u.kg / u.m**3,
        gravitational_constant=G * u.m**3 / u.kg / u.s**2,
        mask=[False, False, False, True],
    )
    a = np.zeros(4) * u.m / u.s**2
    h = Quantity([0, 1, -1, 0] * u.km, uncertainty=[0, 0.01, 0.02, 0.01])
    r, valid = _topographic_slab(a, h, restore=False, **kw)
    np.testing.assert_array_equal(valid, [True, True, True, False])
    np.testing.assert_allclose(
        r.uncertainty.std.m_as(u.m / u.s**2),
        2 * np.pi * G * np.array([0, 2670 * 10, 1645 * 20, 0]),
        rtol=2e-15,
    )
    restored, _ = _topographic_slab(r, h, restore=True, **kw)
    np.testing.assert_array_equal(restored.uncertainty.std.magnitude, np.zeros(4))
    with pytest.raises(ValueError, match="zero height"):
        _topographic_slab(
            a, Quantity([0, 1, -1, 0] * u.m, uncertainty=0.01), restore=False, **kw
        )
    for sign, rho in ((-1, 1645), (1, 2670)):
        change, _ = _topographic_slab(
            a, [sign * 1e-6, 0, 0, 0] * u.m, restore=False, **kw
        )
        assert change.nominal.magnitude[0] / (sign * 1e-6) == pytest.approx(
            -2 * np.pi * G * rho, rel=2e-15, abs=0
        )
