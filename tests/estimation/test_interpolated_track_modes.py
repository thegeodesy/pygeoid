import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch, Interval

from pygeoid.estimation._interpolated_track_modes import _interpolated_track_modes
from pygeoid.estimation._track_responses import _track_responses

T = Epoch(2451545, scale="tt")
END = T + Interval(400)
COV = np.array([[4.0, -1.5], [-1.5, 9.0]])


def _tracks():
    ids = ("a", "b", "left gap", "right gap", "e")
    lmask = np.array([[False, False], [True, False]])
    rmask = np.array([[True, False], [False, False]])
    clear = np.zeros((2, 2), bool)
    qhole = np.array([[False, True], [False, False]])
    rows = [
        ("Jan", [[2, 4], [6, 8]] * u.m, lmask),
        ("Feb", [[10, 20], [30, 40]] * u.m, rmask),
        ("Mar", None, None),
    ]
    tracks = {
        "Jan": (ids, [0, 0, 1, 1, 0] * u.deg, [0, 1, 0, 1, 0] * u.deg),
        "Feb": (ids, [1, 1, 0, 0, 0] * u.deg, [1, 0, 1, 0, 1] * u.deg),
        "Mar": None,
    }
    modes = {
        "Jan": {
            "shared": ([[1, 2], [3, 4]] * u.m, clear),
            "local": ([[2, -1], [5, 6]] * u.m, qhole),
        },
        "Feb": {
            "shared": ([[-2, 1], [4, 6]] * u.m, clear),
            "local": ([[7, 8], [9, -4]] * u.m, clear),
        },
    }
    return tuple(
        _track_responses(
            rows,
            latitudes=[0, 1] * u.deg,
            longitudes=[0, 1] * u.deg,
            tracks=tracks,
            ids=ids,
            registration="node",
            periodic=False,
            unit=u.cm,
            source_names=("shared", "local"),
            modes=modes,
        )
    )


def _solve(left, right, **options):
    return _interpolated_track_modes(
        left,
        right,
        **(
            dict(
                left_epoch=T,
                right_epoch=END,
                epoch=T + Interval(300),
                weights=(0.25, 0.75),
                unit=u.m,
                source_covariance=COV,
            )
            | options
        ),
    )


def test_negative_cross_correlation_and_individual_mode_masks():
    left, right, _ = _tracks()
    out = _solve(left, right)
    assert out.samples[0] is left and out.samples[1] is right
    assert out.ids == left.ids and out.sources == ("shared", "local")
    assert out.epochs == (T, END, T + Interval(300)) and out.weights == (0.25, 0.75)
    # Independent corner samples and elapsed dyadic weights: tracks move
    # between distinct locations. Missing nominal sample at either positive
    # endpoint masks the value; local mode gap at b masks only that mode.
    np.testing.assert_array_equal(
        out.values.m_as(u.m), [30.5, 23.5, np.nan, np.nan, 15.5]
    )
    np.testing.assert_array_equal(out.missing, [False, False, True, True, False])
    expected = np.array(
        [[4.75, -2.5], [3.5, np.nan], [np.nan, np.nan], [np.nan, np.nan], [1.0, 6.5]]
    )
    np.testing.assert_array_equal(out.responses.m_as(u.m), expected)
    np.testing.assert_array_equal(out.response_missing, np.isnan(expected))
    j = np.array([[4.75, -2.5], [1.0, 6.5]])
    cov = np.full((5, 5), np.nan)
    cov[np.ix_([0, 4], [0, 4])] = j @ COV @ j.T
    np.testing.assert_allclose(
        out.covariance.m_as(u.m**2), cov, rtol=0, atol=2e-13, equal_nan=True
    )
    assert out.covariance.m_as(u.m**2)[0, 4] < 0
    cm = _solve(left, right, unit=u.cm)
    np.testing.assert_allclose(
        cm.responses.m_as(u.cm), expected * 100, rtol=0, atol=3e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        cm.covariance.m_as(u.cm**2), cov * 1e4, rtol=0, atol=3e-9, equal_nan=True
    )


def test_endpoints_ignore_zero_weight_gaps_and_modes():
    left, right, gap = _tracks()
    first = _solve(left, right, epoch=T, weights=(1, 0), unit=u.cm)
    last = _solve(left, right, epoch=END, weights=(0, 1), unit=u.cm)
    for result, endpoint in ((first, left), (last, right)):
        np.testing.assert_array_equal(
            result.values.magnitude, endpoint.values.magnitude
        )
        np.testing.assert_array_equal(
            result.responses.magnitude, endpoint.responses.magnitude
        )
        np.testing.assert_array_equal(
            result.response_missing, endpoint.response_missing
        )
        np.testing.assert_array_equal(result.missing, endpoint.missing)
    # Missing map at a zero-weight endpoint has no effect, but a positive
    # weight on a gap does not stand for an exact zero response.
    zero_gap = _solve(left, gap, epoch=T, weights=(1, 0), unit=u.cm)
    np.testing.assert_array_equal(
        zero_gap.responses.magnitude, left.responses.magnitude
    )
    active_gap = _solve(left, gap)
    assert active_gap.missing.all() and active_gap.response_missing.all()
    assert np.isnan(active_gap.covariance.magnitude).all()
    last_gap = _solve(gap, right, epoch=END, weights=(0, 1), unit=u.cm)
    np.testing.assert_array_equal(
        last_gap.responses.magnitude, right.responses.magnitude
    )


def test_contradictory_epochs_weights_and_support_refuse():
    left, right, _ = _tracks()
    for opts in (
        dict(weights=(0.5, 0.5)),
        dict(weights=(1.0, 0.0)),
        dict(weights=(0.25, np.nan)),
        dict(weights=(-0.25, 1.25)),
        dict(epoch=T, weights=(1 - 2e-16, 2e-16)),
        dict(epoch=END + Interval(1)),
        dict(right_epoch=T),
        dict(left_epoch=END, right_epoch=T),
        dict(right_epoch=END.to_scale("tai")),
        dict(source_covariance=[[1, 2], [2, 1]]),
        dict(unit=u.s),
    ):
        with pytest.raises((ValueError, TypeError)):
            _solve(left, right, **opts)
    for changed in (
        right._replace(ids=right.ids[::-1]),
        right._replace(sources=right.sources[::-1]),
        right._replace(month=left.month),
        right._replace(latitude=None),
        right._replace(response_missing=np.zeros((5, 2), bool)),
    ):
        with pytest.raises(ValueError):
            _solve(left, changed)


def test_padded_month_and_impossible_latitude_are_not_track_samples():
    left, right, _ = _tracks()
    for changed in (
        right._replace(month="Jan "),
        right._replace(latitude=np.full(5, 91.0) * u.deg),
    ):
        with pytest.raises(ValueError):
            _solve(left, changed)
