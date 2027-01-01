from datetime import datetime, timedelta

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._glacial_trend import _glacial_trend


def test_epoch():
    m = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([3], [0]),
    )
    t = datetime(2002, 1, 1)
    kw = dict(
        reference=t,
        window=(t - timedelta(days=400), t + timedelta(days=400)),
        year_days=365.25,
        frame="F",
        body="Earth",
        gm=m.gm,
        radius=m.radius,
        tide_system=m.tide_system,
        identity="synthetic",
        prior=(),
    )
    for d in (-10, 0, 10):
        result, hist, year = _glacial_trend(
            m, [0.1] / u.day, [0] / u.day, epoch=t + timedelta(days=d), **kw
        )
        assert result.coefficients.cosine[0] == pytest.approx(3 - 0.1 * d)
        assert year == d / 365.25
    with pytest.raises(ValueError):
        _glacial_trend(
            m, [0.1] / u.day, [0] / u.day, epoch=t, **(kw | dict(prior=hist))
        )
    for bad in [
        dict(epoch=t.replace(fold=1)),
        dict(year_days=True),
        dict(window=(t, t + timedelta(days=1), t)),
    ]:
        with pytest.raises(ValueError):
            _glacial_trend(m, [0.1] / u.day, [0] / u.day, **(kw | dict(epoch=t) | bad))
    corrected, history, _ = _glacial_trend(
        m, [0.1] / u.day, [0] / u.day, epoch=t, **(kw | dict(prior=iter(["first"])))
    )
    assert history == ("first", "synthetic")
