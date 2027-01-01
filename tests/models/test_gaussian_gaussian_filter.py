import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._gaussian_filter import _gaussian_filter


def test_filter():
    h = Harmonics([1, 2, 3], [0, 0, 4])
    m = GravityModel(
        name="M",
        body="Earth",
        tide_system=None,
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=h,
        errors={"formal": h},
    )
    kw = dict(
        definition="6sigma", radius=None, complete=True, identity="test", previous=()
    )
    n, w, f, hist = _gaussian_filter(m, length=6 * np.sqrt(2 * np.log(2)) * u.rad, **kw)
    np.testing.assert_allclose(w, [1, 0.5], rtol=2e-15)
    np.testing.assert_allclose(f.coefficients.cosine, [1, 1, 1.5], rtol=2e-15)
    np.testing.assert_allclose(f.errors["formal"].sine, [0, 0, 2], rtol=2e-15)
    assert _gaussian_filter(m, length=0 * u.rad, **kw)[1].tolist() == [1, 1]
    with pytest.raises(ValueError):
        _gaussian_filter(f, length=1 * u.rad, **(kw | dict(previous=hist)))
