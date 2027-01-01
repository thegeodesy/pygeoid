from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._glacial_trend import _glacial_trend
from pygeoid.models._rate_reference import _rate_reference
from pygeoid.models._reference_period import _reference_period


def setup():
    jan = datetime(2020, 1, 1)
    feb = datetime(2020, 2, 1)
    mar = datetime(2020, 3, 1)
    apr = datetime(2020, 4, 1)
    may = datetime(2020, 5, 1)
    a = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        source=ModelSource("A", "a" * 64),
        coefficients=Harmonics([1, 2, 3, 4, 5, 6], [0, 0, 1, 0, 2, -1]),
    )
    b = replace(
        a, name="B", coefficients=Harmonics([5, 4, 3, -2, 1, 2], [0, 0, 0, 0, 1, 2])
    )
    outside = replace(
        a, name="C", coefficients=Harmonics([8, 7, 3, 6, 1, -3], [0, 0, 1, 0, 3, 1])
    )
    rows = [
        ("jan", a, jan, feb, jan + timedelta(days=10), ("C20-Jan",)),
        ("gap", None, feb, mar, None, ()),
        ("mar", b, mar, apr, mar + timedelta(days=21), ("C20-Mar",)),
        ("outside", outside, apr, may, apr + timedelta(days=5), ("C20-Apr",)),
    ]
    # Clip to Jan 16 / Mar 20: 16 + 19 actual days, plus missing Feb.
    # March's actual solution epoch lies AFTER the clipped endpoint.
    rate = (
        np.array([0.125, 0, -0.25, 0.5, 0.25, -0.125]) / u.day,
        np.array([0, 0, 0.25, 0, -0.125, 0.5]) / u.day,
    )
    kw = dict(
        start=jan + timedelta(days=15),
        end=mar + timedelta(days=19),
        weighting="duration",
        gap_policy="skip",
        reference=jan,
        window=(jan, may),
        year_days=365.25,
        date_convention="civil-naive",
        frame="F",
        body="Earth",
        gm=a.gm,
        radius=a.radius,
        tide_system="zero-tide",
        identity="Glacial model",
    )
    return rows, rate, kw


def before(rows, rate, kw):
    options = {
        k: kw[k]
        for k in (
            "reference",
            "window",
            "year_days",
            "frame",
            "body",
            "gm",
            "radius",
            "tide_system",
            "identity",
        )
    }
    corrected = []
    for key, model, lo, hi, t, prior in rows:
        if model is not None:
            model, _, _ = _glacial_trend(model, *rate, epoch=t, prior=prior, **options)
        corrected.append((key, model, lo, hi))
    return _reference_period(
        corrected, **{k: kw[k] for k in ("start", "end", "weighting", "gap_policy")}
    )


@pytest.mark.parametrize("weighting", ["duration", "equal"])
def test_actual_support_centre_then_subtract_equals_reverse(weighting):
    rows, rate, kw = setup()
    kw = kw | {"weighting": weighting}
    out = _rate_reference(rows, *rate, **kw)
    # Jan actual day 10, March actual day 81 (leap February), April day 96.
    weights = (
        (Fraction(16, 35), Fraction(19, 35))
        if weighting == "duration"
        else (Fraction(1, 2),) * 2
    )
    epoch = weights[0] * 10 + weights[1] * 81
    # Weighted dates not midpoint of the baseline or clipped March window.
    assert out.epoch_anchor == rows[0][4]
    assert out.epoch_offset_days == pytest.approx(float(epoch - 10), abs=2e-14, rel=0)
    assert out.mean_epoch == rows[0][4] + timedelta(days=float(epoch - 10))
    assert out.elapsed_years == pytest.approx(float(epoch) / 365.25, abs=2e-15, rel=0)
    assert out.excluded == (("gap", "missing"), ("outside", "outside reference"))
    assert out.windows == ((kw["start"], rows[0][3]), (rows[2][2], kw["end"]))
    assert out.histories == (
        ("jan", ("C20-Jan", "Glacial model")),
        ("gap", None),
        ("mar", ("C20-Mar", "Glacial model")),
        ("outside", ("C20-Apr", "Glacial model")),
    )
    old, excluded, windows = before(rows, rate, kw)
    assert out.excluded == excluded and out.windows == windows
    actual = out.monthly
    assert actual[0] == old[0] == ("jan", "mar", "outside")
    np.testing.assert_array_equal(actual[1], old[1])
    np.testing.assert_allclose(
        actual[1], [float(weights[0]), float(weights[1]), 0], atol=2e-16, rtol=0
    )
    assert actual[3][1] == ("gap", None) and actual[4][1] is None
    raw, _, _ = _reference_period(
        [(key, m, lo, hi) for key, m, lo, hi, *_ in rows],
        **{k: kw[k] for k in ("start", "end", "weighting", "gap_policy")},
    )
    for name, slope in zip(("cosine", "sine"), rate, strict=True):
        ex = getattr(raw[2].coefficients, name) - float(epoch) * slope.magnitude
        np.testing.assert_allclose(
            getattr(actual[2].coefficients, name), ex, atol=2e-14, rtol=0
        )
        np.testing.assert_allclose(
            getattr(actual[2].coefficients, name),
            getattr(old[2].coefficients, name),
            atol=2e-14,
            rtol=0,
        )
        for idx, day in ((0, 10), (2, 81), (3, 96)):
            x = getattr(actual[3][idx][1].coefficients, name)
            y = getattr(old[3][idx][1].coefficients, name)
            uncorrected = getattr(raw[3][idx][1].coefficients, name)
            np.testing.assert_allclose(
                x,
                uncorrected - float(day - epoch) * slope.magnitude,
                atol=2e-14,
                rtol=0,
            )
            np.testing.assert_allclose(x, y, atol=2e-14, rtol=0)
    # Shifting the original rate reference changes the absolute reference,
    # but cannot change the anomaly correction about the weighted origin.
    shifted = _rate_reference(rows, *rate, **(kw | {"reference": datetime(2000, 1, 1)}))
    for (_, a), (_, b) in zip(actual[3], shifted.monthly[3], strict=True):
        if a is not None:
            np.testing.assert_array_equal(a.coefficients.cosine, b.coefficients.cosine)
            np.testing.assert_array_equal(a.coefficients.sine, b.coefficients.sine)


def test_fractional_microsecond_mean_not_rounded_for_calculation():
    rows, _, kw = setup()
    t = rows[0][2]
    dt = timedelta(microseconds=1)
    zero = replace(rows[0][1], coefficients=Harmonics([0] * 6, [0] * 6))
    observations = [
        ("a", zero, t, t + dt, t, ()),
        ("b", zero, t + dt, t + 2 * dt, t + dt, ()),
    ]
    rate = np.array([1e6, 0, 0, 0, 0, 0]) / u.day
    out = _rate_reference(
        observations,
        rate,
        np.zeros(6) / u.day,
        **(
            kw
            | dict(
                start=t,
                end=t + 2 * dt,
                window=(t, t + 2 * dt),
                reference=t,
                weighting="equal",
            )
        ),
    )
    half_day = 0.5e-6 / 86400
    assert out.epoch_offset_days == pytest.approx(half_day, rel=2e-15, abs=0)
    assert out.mean_epoch in (t, t + dt)  # display datetime cannot express half µs
    np.testing.assert_allclose(
        [m.coefficients.cosine[0] for _, m in out.monthly[3]],
        [half_day * 1e6, -half_day * 1e6],
        rtol=2e-15,
        atol=0,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"date_convention": "UTC"},
        {"year_days": True},
        {"year_days": 0},
        {"gap_policy": "reject"},
        {"tide_system": "mean-tide"},
        {"frame": "G"},
        {"reference": datetime(2020, 1, 1, tzinfo=UTC)},
        {"window": (datetime(2020, 1, 1), datetime(2020, 3, 22))},
    ],
)
def test_invalid_explicit_conventions(change):
    rows, rate, kw = setup()
    with pytest.raises(ValueError):
        _rate_reference(rows, *rate, **(kw | change))


def test_already_applied_and_missing_or_outside_epoch():
    rows, rate, kw = setup()
    key, m, lo, hi, t, prior = rows[0]
    corrected = replace(
        m, source=replace(m.source, notes=("Glacial subtraction earlier",))
    )
    for changed in (
        (key, m, lo, hi, t, (*prior, kw["identity"])),
        (key, corrected, lo, hi, t, prior),
        (key, m, lo, hi, hi, prior),
        (key, m, lo, hi, None, prior),
    ):
        with pytest.raises(ValueError):
            _rate_reference([changed, *rows[1:]], *rate, **kw)
    key, model, lo, hi, t, prior = rows[1]
    with pytest.raises(ValueError, match="Gap"):
        _rate_reference(
            [rows[0], (key, model, lo, hi, lo, prior), *rows[2:]], *rate, **kw
        )


def test_rate_support_and_explicit_year_diagnostic():
    rows, rate, kw = setup()
    one = _rate_reference(rows, *rate, **kw)
    two = _rate_reference(rows, *rate, **(kw | {"year_days": 360}))
    assert one.elapsed_years * 365.25 == pytest.approx(
        two.elapsed_years * 360, rel=2e-15
    )
    np.testing.assert_array_equal(
        one.monthly[2].coefficients.cosine, two.monthly[2].coefficients.cosine
    )
    for invalid in (
        (rate[0][:-1], rate[1]),
        (rate[0], np.array([1, 0, 0, 0, 0, 0]) / u.day),
        (np.array([np.nan, 0, 0, 0, 0, 0]) / u.day, rate[1]),
    ):
        with pytest.raises(ValueError):
            _rate_reference(rows, *invalid, **kw)
    selected = [
        (key, None if m is None else m.select(min_degree=1), lo, hi, t, p)
        for key, m, lo, hi, t, p in rows
    ]
    with pytest.raises(ValueError, match="support"):
        _rate_reference(selected, *rate, **kw)
