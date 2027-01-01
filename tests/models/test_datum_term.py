import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel
from pygeoid.models._degree_zero import _datum_term


def test_datum():
    model = GlobalGravityModel(
        name="S",
        body="Earth",
        tide_system=None,
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0]),
    )
    p = u.m**2 / u.s**2
    g = 10 * u.m / u.s**2
    w = 6e7
    U = np.nextafter(w, np.inf)
    for v in (w, U, w + 10):
        physical, datum, h = _datum_term(
            model, model.gm, model.radius, w0=v * p, u0=w * p, gamma=g
        )
        assert physical.magnitude == 0
        assert datum.magnitude == w - v
        assert h.magnitude == (w - v) / 10
    with pytest.raises(ValueError, match="excluded"):
        _datum_term(
            model.select(min_degree=1),
            model.gm,
            model.radius,
            w0=w * p,
            u0=w * p,
            gamma=g,
        )

    physical, datum, h = _datum_term(
        model,
        model.gm - 6e6 * u.m**3 / u.s**2,
        model.radius,
        w0=0 * p,
        u0=9 * p,
        gamma=g,
    )
    assert (physical + datum - g * h).m_as(p) == 0
    with pytest.raises(ValueError, match="Unrepresentable"):
        _datum_term(model, model.gm, model.radius, w0=1e308 * p, u0=-1e308 * p, gamma=g)
