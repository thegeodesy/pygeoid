"""Independent unequal-fold descriptive scores and provenance checks."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._held_out_region_summary import _held_out_region_summary
from pygeoid.estimation._regional_holdout import _regional_holdout

META = ("F", "2024", "zero-tide", "geoid", "datum")
IDS = tuple("abcdef")
REGIONS = ("small", "large", "other", "empty")
GROUPS = ("small", "large", "large", "large", "other", "other")
VALUES = np.array([1, 2, 4, 6, 8, 9], dtype=float)


def fixture(prior=(), values=VALUES):
    rows = [
        (key, "site-" + key, ("ancestor-" + key,), group, True, True, True)
        for key, group in zip(IDS, GROUPS, strict=True)
    ]
    observed = Quantity.from_responses(
        values * u.m, {Source("independent", True): np.eye(6)}
    )
    prediction = Quantity.exact(np.zeros(6) * u.m)
    folds = _regional_holdout(
        (ObservationVector(IDS, observed), META),
        (ObservationVector(IDS, prediction), META),
        rows=rows,
        strata=REGIONS,
        offset_id="offset",
        prior_training=prior,
        provenance_complete=True,
        kind="orthometric-geoid",
        conventions=META,
    )
    return rows, folds


def test_unequal_groups_pooled_and_equal_region_scores():
    rows, folds = fixture()
    result = _held_out_region_summary(
        folds, rows=rows, prior_training=(), provenance_complete=True
    )
    # Independent arithmetic: each fit is the mean of its complement,
    # because the synthetic source covariance is the identity.
    shifted = VALUES.copy()
    for region in REGIONS[:-1]:
        mask = np.array(GROUPS) == region
        shifted[mask] -= np.mean(VALUES[~mask])
    for i, values in enumerate((VALUES, shifted)):
        expected = np.sqrt(np.mean(values**2))
        equal = np.sqrt(
            np.mean([np.mean(values[np.array(GROUPS) == g] ** 2) for g in REGIONS[:-1]])
        )
        mean = np.mean([np.mean(values[np.array(GROUPS) == g]) for g in REGIONS[:-1]])
        assert result.pooled.aggregate_rms[i].m_as(u.m) == pytest.approx(
            expected, abs=2e-14
        )
        assert result.equal_regions.aggregate_rms[i].m_as(u.m) == pytest.approx(
            equal, abs=2e-14
        )
        assert result.equal_mean[i].m_as(u.m) == pytest.approx(mean, abs=2e-14)
        assert abs(expected - equal) > 0.1
    assert tuple(result.regions) == REGIONS
    assert result.included == 6 and result.excluded == 0
    small = result.regions["small"]
    assert small.training_regions == ("large", "other")
    assert small.training_ids == tuple("bcdef") and small.held_ids == ("a",)
    assert small.included == 1 and small.fold is folds["small"]
    assert result.regions["empty"].included == 0
    assert result.regions["empty"].fold.failure


def test_failed_leaking_fold_retains_exclusions_not_zero_scores():
    prior = ("ancestor-a",)
    rows, folds = fixture(prior)
    result = _held_out_region_summary(
        folds, rows=rows, prior_training=prior, provenance_complete=True
    )
    assert result.included == 5 and result.excluded == 1
    assert result.regions["small"].excluded == 1
    assert result.regions["small"].fold.failure
    assert result.regions["empty"].excluded == 0
    assert not result.pooled.common[0]
    assert result.pooled.aggregate_rms[0].m_as(u.m) == pytest.approx(
        np.sqrt(np.mean(VALUES[1:] ** 2)), abs=2e-14
    )
    assert "small" in result.equal_regions.regions
    assert result.equal_regions.regions["small"]["status"] == "empty"


def test_purported_success_with_leaking_training_provenance_rejected():
    rows, folds = fixture()
    with pytest.raises(ValueError, match="leaking"):
        _held_out_region_summary(
            folds, rows=rows, prior_training=("ancestor-a",), provenance_complete=True
        )
    # Falsely reassign a successful fold to another region.
    wrong = folds | {"small": folds["other"]}
    with pytest.raises(ValueError, match="identities"):
        _held_out_region_summary(
            wrong, rows=rows, prior_training=(), provenance_complete=True
        )
    with pytest.raises(ValueError, match="provenance"):
        _held_out_region_summary(
            folds, rows=rows, prior_training=(), provenance_complete=False
        )


def test_all_failed_folds_have_no_scores():
    rows, folds = fixture(tuple("ancestor-" + key for key in IDS))
    result = _held_out_region_summary(
        folds,
        rows=rows,
        prior_training=tuple("ancestor-" + key for key in IDS),
        provenance_complete=True,
    )
    assert result.included == 0 and result.excluded == 6
    assert result.pooled.aggregate_rms == (None, None)
    assert result.equal_regions.aggregate_rms == (None, None)
    assert result.equal_mean == (None, None)


def test_observed_zero_scores_are_not_missing():
    rows, folds = fixture(values=np.zeros(len(IDS)))
    result = _held_out_region_summary(
        folds, rows=rows, prior_training=(), provenance_complete=True
    )
    assert result.included == 6 and result.excluded == 0
    assert all(score == 0 * u.m for score in result.pooled.aggregate_rms)
    assert all(score == 0 * u.m for score in result.equal_regions.aggregate_rms)
    assert result.regions["empty"].fold.failure
