import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._density_field import _density_field
from pygeoid.models._geoid_samples import _geoid_samples
from pygeoid.models._harmonic_heights import _harmonic_heights


def test_density_mean_and_longitude():
    unit = u.g / u.cm**3
    h = Harmonics([2.5, 0, 0, 0, 0, 0.04], [0, 0, 0, 0, 0, -0.025])
    coords = ([0, 0, 90] * u.deg, [0, 45, 0] * u.deg)
    kw = dict(
        radius=2 * u.km,
        body="Sphere",
        frame="Fixed",
        ids=["a", "b", "c"],
        mask=[False] * 3,
        block_size=2,
    )
    _, values, _, _, _, _, mean = _density_field(h, *coords, density_unit=unit, **kw)
    np.testing.assert_allclose(
        values.magnitude,
        2500 + np.sqrt(15) / 2 * np.array([40, -25, 0]),
        atol=2e-12,
        rtol=0,
    )
    assert mean.m_as(u.kg / u.m**3) == pytest.approx(2500)
    with pytest.raises(TypeError):
        _density_field(h, *coords, density_unit=2 * unit, **kw)


def test_explicit_height_support():
    angles = [0, 90] * u.deg
    h = Harmonics([1], [0])
    for ids in ("ab", ("a", ""), {"a", "b"}):
        with pytest.raises((TypeError, ValueError)):
            _harmonic_heights(
                h,
                angles,
                angles,
                unit=u.km,
                ids=ids,
                missing=[False, False],
                block_size=1,
            )


def test_aligned_geoid_density():
    labels = ("p", "q", "r")
    cols = [
        (labels, [1, 2, 3] * unit, [False, True, False])
        for unit in (u.m**2 / u.s**2, u.m**2 / u.s**2, u.m / u.s**2, u.m)
    ]
    _, _, (_, corr, _, _) = _geoid_samples(
        labels, cols, density=[2, 4, 6] * u.kg / u.m**3, G=1 * u.m**3 / u.kg / u.s**2
    )
    np.testing.assert_allclose(corr.magnitude, np.pi * np.array([4, np.nan, 36]))
