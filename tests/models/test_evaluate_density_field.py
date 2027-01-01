import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._density_field import _density_field


def test_surface():
    h = Harmonics([3000, 0, 0, 0, 0, 100], [0] * 6)
    kw = dict(
        density_unit=u.kg / u.m**3,
        radius=2 * u.m,
        body="S",
        frame="F",
        ids=("a", "b", "c"),
        mask=[False, False, True],
        block_size=1,
    )
    _, v, mask, r, b, f, mean = _density_field(
        h, [0, 90, 0] * u.deg, [0, 45, 90] * u.deg, **kw
    )
    np.testing.assert_allclose(
        v.magnitude[:2], [3000 + 100 * np.sqrt(15) / 2, 3000], atol=1e-11
    )
    assert mean.magnitude == 3000 and np.isnan(v.magnitude[2])
    with pytest.raises(ValueError):
        _density_field(
            h, [0, 90, 0] * u.deg, [0, 45, 90] * u.deg, **(kw | dict(radius=0 * u.m))
        )
