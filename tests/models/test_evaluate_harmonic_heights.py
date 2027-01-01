import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._harmonic_heights import _harmonic_heights


def test_tesseral():
    h = Harmonics([3, 0, 2], [0, 0, 1])
    for block in (1, 4):
        ids, v, mask = _harmonic_heights(
            h,
            [0, 90, 0] * u.deg,
            [90, 0, 0] * u.deg,
            unit=u.m,
            ids=("a", "b", "c"),
            missing=[False, False, True],
            block_size=block,
        )
        np.testing.assert_allclose(v.magnitude[:2], [3 + np.sqrt(3), 3], atol=1e-14)
        assert np.isnan(v.magnitude[2]) and ids == ("a", "b", "c")
