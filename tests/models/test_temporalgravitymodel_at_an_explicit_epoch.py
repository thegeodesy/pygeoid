from datetime import datetime, timedelta
from math import cos, pi, sin

import pytest

from pygeoid import u
from pygeoid.models import GlobalGravityModel, ModelSource, TemporalGravityModel


def model(entries, convention="gregorian-julian-year"):
    return TemporalGravityModel(
        degree=0,
        entries=(entries,),
        convention=convention,
        name="synthetic",
        body="Earth",
        frame="test",
        gm=1e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        tide_system="zero-tide",
        source=ModelSource("synthetic", "0" * 64),
    )


def test_numeric_terms_origin_and_signed_responses():
    terms = (
        ("rate", ("linear", (2, 0), 2000.0, None)),
        ("sine", ("sine", (3, 0), 2000.0, 1)),
        ("cosine", ("cosine", (5, 0), 2000.0, 1)),
    )
    m = model(((1999, 2002, ("base", (1, 0)), terms),), "explicit-year")
    r = m.at_epoch_with_responses(2000.0, convention="explicit-year")
    assert isinstance(r.model, GlobalGravityModel)
    assert r.model.coefficients.cosine[0] == 6
    assert r.responses == (
        (("base", 1.0), ("rate", 0.0), ("sine", 0.0), ("cosine", 1.0)),
    )
    assert dict(r.model.errors) == {}
    r = m.at_epoch_with_responses(1999.75, convention="explicit-year")
    assert r.model.coefficients.cosine[0] == pytest.approx(-2.5, abs=2e-15)
    assert dict(r.responses[0])["rate"] == -0.25
    assert dict(r.responses[0])["sine"] == -1
    with pytest.raises(ValueError, match="convention"):
        m.at_epoch(2000, convention="different")


def test_leap_day_and_half_open_boundary():
    a, b, c = datetime(2020, 2, 28), datetime(2020, 3, 1), datetime(2020, 3, 2)
    origin = b
    terms = (
        ("trend", ("linear", (2, 0), origin, None)),
        ("sine", ("sine", (3, 0), origin, 1)),
        ("cos", ("cosine", (5, 0), origin, 1)),
    )
    windows = ((a, b, ("old", (1, 0)), terms), (b, c, ("new", (7, 0)), ()))
    m = model(windows)
    r = m.at_epoch_with_responses(a + timedelta(days=1), convention=m.convention)
    t = -1 / 365.25
    expected = 1 + 2 * t + 3 * sin(2 * pi * t) + 5 * cos(2 * pi * t)
    assert r.model.coefficients.cosine[0] == pytest.approx(expected, abs=2e-15)
    assert dict(r.responses[0])["trend"] == t
    assert "2020-02-29" in r.model.source.notes[-2]
    assert m.at_epoch(b, convention=m.convention).coefficients.cosine[0] == 7
    with pytest.raises(ValueError, match="window"):
        m.at_epoch(c, convention=m.convention)
    with pytest.raises(ValueError, match="window"):
        model((windows[0],)).at_epoch(b, convention=m.convention)
    with pytest.raises(ValueError, match="Overlapping"):
        model((windows[0], (a, c, ("overlap", (2, 0)), ()))).at_epoch(
            b, convention=m.convention
        )


def test_static_and_invalid_time():
    m = model(((None, None, ("static", (2, 0)), ()),))
    epoch = datetime(2020, 2, 29)
    r = m.at_epoch_with_responses(epoch, convention=m.convention)
    assert r.static_support == (0,)
    assert r.responses == ((("static", 1.0),),)
    with pytest.raises(ValueError):
        m.at_epoch(2020.0, convention=m.convention)


def test_all_time_windows_are_validated_before_resolution():
    a, b, c = datetime(2020, 2, 28), datetime(2020, 3, 1), datetime(2020, 3, 2)
    valid = (a, b, ("base", (1, 0)), ())
    for term in (
        ("linear", (2, 0), 2000.0, None),  # numerical origin in a civil field
        ("cosine", (1, 0), a, -1),
        ("sine", (1, 0), a, None),
        ("constant", (1, 0), a, 1),
        ("linear", (float("nan"), 0), b, None),
        ("sine", (0, 1), a, 1),  # inactive zonal sine coefficient
    ):
        later = (b, c, ("base", (2, 0)), (("change", term),))
        with pytest.raises(ValueError):
            model((valid, later)).at_epoch(a, convention="gregorian-julian-year")


def test_packed_order_is_explicit_and_temporal_terms_are_frozen():
    values = [1, 0]
    changes = [("rate", ("linear", [2, 0], 2000, None))]
    field = model([(1999, 2002, ("base", values), iter(changes))], "years")
    values[0] = 3
    changes[0][1][1][0] = 8
    for _ in range(2):
        result = field.at_epoch(2001, convention="years")
        assert result.coefficients.cosine[0] == 3
    with pytest.raises(TypeError):
        field.entries[0][0][2][1][0] = 5
    with pytest.raises(ValueError, match="ordered"):
        model({(None, None, ("base", (1, 0)), ())})


def test_civil_microsecond_boundary_and_per_term_origins():
    join = datetime(2024, 2, 29)
    start = join - timedelta(days=1)
    end = join + timedelta(days=1)
    previous = join - timedelta(microseconds=1)
    trend = ("trend", ("linear", (1, 0), start, None))
    seasonal = ("annual", ("cosine", (2, 0), join, 1))
    field = model(
        (
            (start, join, ("old", (1, 0)), ()),
            (join, end, ("new", (3, 0)), (trend, seasonal)),
        )
    )
    assert (
        field.at_epoch(previous, convention=field.convention).coefficients.cosine[0]
        == 1
    )
    at_join = field.at_epoch_with_responses(join, convention=field.convention)
    assert at_join.responses == ((("new", 1.0), ("trend", 4 / 1461), ("annual", 1.0)),)
    assert at_join.model.coefficients.cosine[0] == 5 + 4 / 1461
