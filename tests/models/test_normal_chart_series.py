import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel
from pygeoid.models._chart_series import _chart_series


def test_zonals():
    c = np.zeros(harmonic_size(12))
    s = c.copy()
    for n in (0, 2, 4, 10, 12):
        c[harmonic_index(n, 0)] = 3
    m = GravityModel(
        name="M",
        body="Earth",
        tide_system=None,
        gm=2 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics(c, s),
    )
    n, raw, res, diff, p, g, mask = _chart_series(
        m,
        {0: 3, 2: 4, 4: 1, 10: 2},
        degrees=(0, 2, 4, 10, 12),
        radius=2 * u.m,
        excluded=(0, 10),
    )
    assert raw.tolist() == [9] * 5
    assert res.tolist() == [0, -1, 2, 1, 3]
    assert diff.tolist() == [0, 1, 4, 1, 9]
    assert mask == (True, False, False, True, False)
    np.testing.assert_allclose(p.magnitude, [0, 1, 2, 1, 3], rtol=1e-15)
    with pytest.raises(ValueError):
        _chart_series(m, {}, degrees=(13,), radius=m.radius, excluded=())
    with pytest.raises(ValueError):
        _chart_series(m, {}, degrees=(0,), radius=m.radius, excluded=(False,))
