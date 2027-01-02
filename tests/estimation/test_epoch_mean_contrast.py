import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._epoch_mean_contrast import _epoch_mean_contrast
from pygeoid.models import ModelSource, TemporalGravityModel
from pygeoid.models._interval_coefficients import _interval_coefficients

CONVENTION = "synthetic numerical years"
SUPPORT = ((1, "C"), (0, "C"))
SOURCES = ("second", "drift", "monopole", "first")


def _assembled(year):
    # Same monopole and shared drift parameter across the validity boundary.
    # Distinct base parameters for each window. The epoch assembler
    # selects one window; the exact interval assembler averages both.
    windows = [
        ((None, None, ("monopole", (1, 0)), ()),),
        tuple(
            (
                lo,
                hi,
                (label, (value, 0)),
                (("drift", ("linear", (2, 0), 0, None)),),
            )
            for lo, hi, label, value in ((0, 1, "first", 13), (1, 3, "second", 15))
        ),
        ((None, None, ("explicit zero", (0, 0)), ()),),
    ]
    model = TemporalGravityModel(
        degree=1,
        entries=windows,
        convention=CONVENTION,
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        source=ModelSource("synthetic", "a" * 64),
    )
    epoch = model.at_epoch_with_responses(year, convention=CONVENTION)
    c = []
    for lo, hi, label, value in ((0, 1, "first", 13), (1, 3, "second", 15)):
        c.extend(
            [
                ("drift", (lo, hi, "linear", 2, 0, None)),
                (label, (lo, hi, "constant", value, 0, None)),
            ]
        )
    zero = [("explicit zero", (0, 3, "constant", 0, 0, None))]
    # Monopole deliberately split over nonbinary relative durations.
    mono = [
        ("monopole", (lo, hi, "constant", 1, 0, None)) for lo, hi in ((0, 1), (1, 3))
    ]
    average = _interval_coefficients(
        1, [(mono, zero), (c, zero), (zero, zero)], start=0, end=3, retain_metadata=True
    )
    # Check nominal model contrast against independent integral. The constant
    # and shared drift have mean (13+2*15)/3 and 3, respectively.
    expected_epoch = 2 * year + (13 if year < 1 else 15)
    expected_mean = 3 + (13 + 2 * 15) / 3
    assert epoch.model.coefficients.cosine[1] == pytest.approx(
        expected_epoch, abs=3e-15, rel=0
    )
    assert average.harmonics.cosine[1] == pytest.approx(expected_mean, abs=4e-15, rel=0)
    assert average.harmonics.cosine[0] == 1
    # Reverse output label order and terms for the average deliberately.
    lhs = {key: epoch.responses[key[0]] for key in SUPPORT}
    rhs = {key: tuple(reversed(average.responses[key[0]][0])) for key in SUPPORT[::-1]}
    return lhs, rhs


def _expected(year):
    epoch = np.array([[float(year >= 1), year, 0, float(year < 1)], [0, 0, 1, 0]])
    mean = np.array([[2 / 3, 1.5, 0, 1 / 3], [0, 0, 1, 0]])
    return np.vstack([epoch, mean, epoch - mean])


@pytest.mark.parametrize("year", [0.5, 1.0, 1.5, 2.0])
def test_epoch_minus_own_interval_mean(year):
    lhs, rhs = _assembled(year)
    # Native trend variance in coefficient²/year²; other parameters in
    # coefficient². The independent formal errors are declared, not inferred.
    formal = np.diag([16.0, 4.0, 36.0, 9.0])
    calibrated = np.diag([6.0, 2.0, 3.0, 5.0])
    calibrated[0, 1] = calibrated[1, 0] = -0.5
    expected = _expected(year)
    result = _epoch_mean_contrast(
        lhs, rhs, source_ids=iter(SOURCES), formal=formal, calibrated=calibrated
    )
    assert result["support"] == SUPPORT and result["source_ids"] == SOURCES
    assert result["rows"] == SUPPORT
    np.testing.assert_allclose(result["response"], expected[4:], rtol=0, atol=2e-15)
    np.testing.assert_allclose(
        result["epoch_response"], expected[:2], rtol=0, atol=2e-15
    )
    np.testing.assert_allclose(
        result["mean_response"], expected[2:4], rtol=0, atol=2e-15
    )
    # Exact shared constant cancellation, even with a 1/3 + 2/3 split.
    np.testing.assert_array_equal(result["response"][:, 2], 0)
    np.testing.assert_array_equal(result["response"][1], 0)
    if year == 1.5:
        assert result["response"][0, 1] == 0
    for name, cov in (("formal", formal), ("calibrated", calibrated)):
        np.testing.assert_allclose(
            result[name], expected[4:] @ cov @ expected[4:].T, rtol=0, atol=6e-14
        )
        np.testing.assert_array_equal(result[name][-1], 0)
    # Direct scalar variance of right/left local terms and shared drift.
    local = (4 / 9 * 16 + 4 / 9 * 9) if year < 1 else (16 + 9) / 9
    assert result["formal"][-2, -2] == pytest.approx(
        local + 4 * (year - 1.5) ** 2, rel=0, abs=2e-14
    )


def test_unknown_covariance_cancels_only_for_zero_response():
    lhs, rhs = _assembled(1.5)
    # Unknown monopole and drift disappear from both contrast rows.
    cov = np.diag([16.0, np.nan, np.nan, 9.0])
    cov[0, 1] = cov[1, 0] = np.nan
    result = _epoch_mean_contrast(
        lhs, rhs, source_ids=SOURCES, formal=cov, calibrated=None
    )
    assert result["calibrated"] is None
    assert np.isfinite(result["formal"]).all()
    assert result["formal"][-2, -2] == pytest.approx(25 / 9, rel=0, abs=2e-15)
    np.testing.assert_array_equal(result["formal"][-1], 0)
    cov[0, 3] = cov[3, 0] = np.nan  # active local cross covariance not inferred
    other = _epoch_mean_contrast(
        lhs, rhs, source_ids=SOURCES, formal=None, calibrated=cov
    )
    assert other["formal"] is None and np.isnan(other["calibrated"][-2, -2])
    np.testing.assert_array_equal(other["calibrated"][-1], 0)


def test_invalid_or_missing_support_not_zero():
    lhs, rhs = _assembled(2)
    opts = dict(source_ids=SOURCES, formal=None, calibrated=None)
    for epoch, mean, changes in (
        ({}, {}, {}),
        (lhs, {SUPPORT[0]: rhs[SUPPORT[0]]}, {}),
        (lhs, rhs | {SUPPORT[0]: None}, {}),
        (lhs, rhs | {SUPPORT[0]: []}, {}),
        (lhs, rhs | {SUPPORT[0]: [("undeclared", 0)]}, {}),
        (lhs, rhs | {SUPPORT[0]: [("monopole", np.nan)]}, {}),
        (lhs, rhs, {"source_ids": SOURCES[:-1]}),
        (lhs, rhs, {"source_ids": (*SOURCES, "monopole")}),
        (lhs, rhs, {"source_ids": set(SOURCES)}),
        (lhs, rhs, {"formal": np.diag([1, 1, -1, 1])}),
    ):
        with pytest.raises(ValueError):
            _epoch_mean_contrast(epoch, mean, **(opts | changes))
    limit = np.finfo(float).max
    with pytest.raises(ValueError, match="Unrepresentable"):
        _epoch_mean_contrast(
            {"x": [("monopole", limit)]}, {"x": [("monopole", -limit)]}, **opts
        )


def test_cancellation_does_not_require_representable_marginals():
    # Squaring this shared response would overflow, but subtracting its
    # identical mean response first leaves just one independent parameter.
    epoch = {"C00": [("common", 1e308), ("local", 1)]}
    mean = {"C00": [("common", 1e308), ("local", 0)]}
    result = _epoch_mean_contrast(
        epoch,
        mean,
        source_ids=("local", "common"),
        formal=np.diag([4.0, 1.0]),
        calibrated=np.diag([9.0, np.nan]),
    )
    np.testing.assert_array_equal(result["response"], [[1, 0]])
    np.testing.assert_array_equal(result["formal"], [[4]])
    np.testing.assert_array_equal(result["calibrated"], [[9]])


def test_shared_drift_sign_across_two_coefficient_channels():
    # Native shared drift column changes both selected coefficients with
    # opposite signs. Independent local errors enter separate columns.
    epoch = {
        "C10": [("drift", 2), ("c-local", 1)],
        "S11": [("s-local", 1), ("drift", -2)],
    }
    mean = {"S11": [("drift", -1)], "C10": [("drift", 1)]}
    result = _epoch_mean_contrast(
        epoch,
        mean,
        source_ids=("s-local", "drift", "c-local"),
        formal=np.diag([9.0, 4.0, 1.0]),
        calibrated=None,
    )
    np.testing.assert_array_equal(result["response"], [[0, 1, 1], [1, -1, 0]])
    np.testing.assert_array_equal(result["formal"], [[5, -4], [-4, 13]])


def test_conversion_must_not_hide_unresolved_temporal_dependence():
    small = np.finfo(np.longdouble).tiny
    if float(small) != 0:
        pytest.skip("Long double has the binary64 exponent range")
    with pytest.raises(ValueError, match="Unrepresentable"):
        _epoch_mean_contrast(
            {"C": [("shared", small)]},
            {"C": [("shared", 0)]},
            source_ids=["shared"],
            formal=[[np.nan]],
            calibrated=None,
        )
