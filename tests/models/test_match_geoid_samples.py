import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._geoid_samples import _geoid_samples


def test_surfaces():
    ids = ("sea", "land", "ocean", "gap")
    p = u.m**2 / u.s**2
    columns = [
        (ids, [10, 20, -10, 0] * p, [False] * 4),
        (ids, [9, 19, -9, 0] * p, [False] * 4),
        (ids, [10] * 4 * u.m / u.s**2, [False] * 4),
        (ids, [0, 1, -1, 0] * u.m, [False, False, False, True]),
    ]
    kw = dict(density=1000 * u.kg / u.m**3, G=1e-10 * u.m**3 / u.kg / u.s**2)
    labels, mask, (first, c, n70, n71) = _geoid_samples(ids, columns, **kw)
    assert labels == ids and mask.tolist() == [False, False, False, True]
    np.testing.assert_allclose(first.magnitude[:3], [1, 2, -1])
    np.testing.assert_allclose(c.magnitude[:3], [0, 2 * np.pi * 1e-8, 2 * np.pi * 1e-8])
    with pytest.raises(ValueError):
        _geoid_samples(ids, [(ids[::-1], *columns[0][1:]), *columns[1:]], **kw)
