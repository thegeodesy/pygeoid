from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._glacial_interval import _glacial_interval


def _fixture():
    origin = datetime(2020, 1, 1)

    def d(n):
        return origin + timedelta(days=n)

    model = GravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=2 * u.m,
        source=ModelSource("A", "a" * 64),
        coefficients=Harmonics([10, 0, 2], [0, 0, -1]),
    )
    # One day at day 0 and three days at days 10-13: centroid 8.75 days.
    arcs = (("a", d(0), d(1)), ("b", d(10), d(13)))
    rows = (
        ("jan", model, d(0), d(31), arcs, ("C20",)),
        ("feb", None, d(31), d(60), (), ()),
    )
    opts = dict(
        reference=origin,
        window=(d(0), d(60)),
        year_days=365.25,
        date_convention="civil-naive",
        frame=model.frame,
        body=model.body,
        gm=model.gm,
        radius=model.radius,
        tide_system=model.tide_system,
        identity="rate",
    )
    return rows, opts


def test_observed_duration_mean_and_provenance():
    rows, opts = _fixture()
    # Independent polynomial integral: [t²/2]_0^1 + [t²/2]_10^13,
    # divided by 4 days; 35/4 days, not calendar midpoint 15.5.
    c = np.array([0.5, 0, -0.25]) / u.day
    s = np.array([0, 0, 0.125]) / u.day
    result, audit = _glacial_interval(rows, c, s, **opts)
    m = result[0][1]
    np.testing.assert_allclose(
        m.coefficients.cosine, [5.625, 0, 4.1875], atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        m.coefficients.sine, [0, 0, -2.09375], atol=2e-14, rtol=0
    )
    assert audit[0][1]["elapsed_days"] == 8.75
    assert audit[0][1]["coverage_days"] == 4
    assert audit[0][1]["weights"] == (0.25, 0.75)
    assert audit[0][1]["history"] == ("C20", "rate")
    assert audit[0][1]["arcs"] == rows[0][4]
    assert result[1][1] is None and audit[1][1] is None
    assert m.source.notes[-1] == "Glacial subtraction rate"
    with pytest.raises(ValueError, match="already applied"):
        _glacial_interval([(rows[0][0], m, *rows[0][2:])], c, s, **opts)


def test_zero_rate_and_submicrosecond_centroid():
    rows, opts = _fixture()
    row = rows[0]
    t = row[2]
    dt = timedelta(microseconds=1)
    zero = np.zeros(3) / u.day
    res, audit = _glacial_interval(rows, zero, zero, **opts)
    np.testing.assert_array_equal(
        res[0][1].coefficients.cosine, row[1].coefficients.cosine
    )
    short = (
        "jan",
        replace(row[1], coefficients=Harmonics([0, 0, 0], [0, 0, 0])),
        t,
        t + dt,
        (("short", t, t + dt),),
        (),
    )
    res, audit = _glacial_interval([short], np.array([1e6, 0, 0]) / u.day, zero, **opts)
    assert res[0][1].coefficients.cosine[0] == pytest.approx(-0.5 / 86400, rel=2e-15)


@pytest.mark.parametrize(
    "change", ["overlap", "outside", "duplicate", "missing", "history"]
)
def test_invalid_support(change):
    rows, opts = _fixture()
    key, m, lo, hi, arcs, prior = rows[0]
    if change == "overlap":
        arcs += (("c", lo, lo + timedelta(days=2)),)
    elif change == "outside":
        arcs += (("c", hi, hi + timedelta(days=1)),)
    elif change == "duplicate":
        arcs += (("a", lo + timedelta(days=2), lo + timedelta(days=3)),)
    elif change == "missing":
        m = None
    else:
        prior = ("rate",)
    zero = np.zeros(3) / u.day
    with pytest.raises(ValueError):
        _glacial_interval([(key, m, lo, hi, arcs, prior)], zero, zero, **opts)
