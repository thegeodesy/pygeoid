import numpy as np
import pytest
from thegeodesy.numerics import Harmonics

from pygeoid import u
from pygeoid.models import GravityModel
from pygeoid.models._band_filter import _band_filter


def test_band():
    h = Harmonics(np.ones(10), np.zeros(10))
    m = GravityModel(
        name="M",
        body="Earth",
        tide_system=None,
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=h,
        errors={"formal": h},
    )
    for width, expected in [(0, [1, 1, 0, 0]), (2, [1, 1, 0.5625, 0])]:
        n, w, r = _band_filter(m, cutoff=1, transition_width=width, complete=True)
        assert n.tolist() == [0, 1, 2, 3]
        assert w.tolist() == expected
        assert (
            r.coefficients.cosine.tolist() == np.repeat(expected, [1, 2, 3, 4]).tolist()
        )
        assert r.errors["formal"].cosine.tolist() == r.coefficients.cosine.tolist()
        assert r.degree == 3
    n, w, r = _band_filter(
        m.select(min_degree=1), cutoff=1, transition_width=2, complete=True
    )
    assert n.tolist() == [1, 2, 3] and r.first_degree == 1
    with pytest.raises(ValueError):
        _band_filter(m, cutoff=1, transition_width=2, complete=False)
