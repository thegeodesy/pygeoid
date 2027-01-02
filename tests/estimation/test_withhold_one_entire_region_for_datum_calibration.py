"""Synthetic geographic folds with known signed source responses."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._regional_holdout import _regional_holdout

META = ("F", "2020", "zero-tide", "geoid", "synthetic datum")
IDS = tuple("abcdef")
STRATA = ("west", "east", "north")
ATOL = 5e-14


def example():
    common = Source("common calibration", True)
    independent = Source("independent rows", True)
    # Observed heights in centimetres, predictions in metres (reverse order).
    q = Quantity.from_responses(
        np.arange(1, 12, 2) * 100.0 * u.cm,
        {common: np.full((6, 1), 200.0), independent: 100 * np.eye(6)},
    )
    obs = ObservationVector(IDS, q), META
    pred = (
        ObservationVector(IDS[::-1], Quantity.from_responses(np.zeros(6) * u.m, {})),
        META,
    )
    rows = [
        (k, "site-" + k, ("ancestor-" + k,), STRATA[i // 2], True, True, True)
        for i, k in enumerate(IDS)
    ]
    kw = dict(
        rows=rows,
        strata=STRATA,
        offset_id="constant",
        prior_training=(),
        provenance_complete=True,
        kind="orthometric-geoid",
        conventions=META,
    )
    return obs, pred, kw, common


def test_entire_region_excluded_from_fit_and_scores():
    obs, pred, kw, common = example()
    result = _regional_holdout(obs, pred, **kw)
    assert tuple(result) == STRATA
    # Covariance of training is I + 4 11^T, so GLS gain is exactly 1/4.
    # Closed form means 8,6,4 of the four remaining values; no held input.
    # Corrected held values [-7,-5],[-1,1],[5,7] in metres.
    expected = [(-7, -5), (-1, 1), (5, 7)]
    for i, region in enumerate(STRATA):
        fold = result[region]
        assert fold.failure is None
        fit = fold.fit
        held = IDS[2 * i : 2 * i + 2]
        train = tuple(k for k in IDS if k not in held)
        assert fit.training_raw.ids == train
        assert fit.held_out_raw.ids == held
        assert fit.offset.nominal.m_as(u.m) == pytest.approx(8 - 2 * i, abs=ATOL, rel=0)
        np.testing.assert_allclose(fit.gain, [[0.25] * 4], atol=ATOL, rtol=0)
        v = fit.held_out_residuals.values
        np.testing.assert_allclose(v.nominal.m_as(u.m), expected[i], atol=ATOL, rtol=0)
        # Shared common source cancels; remaining covariance is I + 11^T/4.
        np.testing.assert_allclose(
            v.covariance(v).m_as(u.m**2), np.eye(2) + 0.25, atol=ATOL, rtol=0
        )
        assert np.max(abs(v.responses[common].toarray())) < ATOL
        raw, shifted = fold.score.pooled["common"]
        assert raw["count"] == shifted["count"] == 2
        assert shifted["mean"].m_as(u.m) == pytest.approx(-6 + 6 * i, abs=ATOL, rel=0)
        assert shifted["centred_rms"].m_as(u.m) == pytest.approx(1, abs=ATOL)
        assert shifted["raw_rms"].m_as(u.m) == pytest.approx(
            np.sqrt(37 if i != 1 else 1), abs=ATOL, rel=0
        )
        assert tuple(fold.score.regions) == (region,)

        # Perturb exactly the current held region. Its fit and gain do not change.
        delta = np.zeros(6)
        delta[2 * i : 2 * i + 2] = [600, -400]
        altered = Quantity.from_responses(
            obs[0].values.nominal + delta * u.cm, obs[0].values.responses
        )
        other = _regional_holdout((ObservationVector(IDS, altered), META), pred, **kw)
        assert other[region].fit.offset.nominal.m_as(u.m) == fit.offset.nominal.m_as(
            u.m
        )
        np.testing.assert_array_equal(other[region].fit.gain, fit.gain)
        np.testing.assert_allclose(
            other[region].fit.held_out_residuals.values.nominal.m_as(u.m),
            np.asarray(expected[i]) + [6, -4],
            atol=ATOL,
            rtol=0,
        )


def test_failed_folds_are_unfilled_and_zero_is_not_missing():
    obs, pred, kw, _ = example()
    # Prior model lineage overlaps only west test rows. East and north remain
    # valid. Extra declared region has no held data, not a zero score.
    result = _regional_holdout(
        obs,
        pred,
        **(
            kw
            | {
                "prior_training": ("ancestor-a",),
                "strata": STRATA + ("empty",),
            }
        ),
    )
    for key in ("west", "empty"):
        assert result[key].fit is None and result[key].score is None
        assert result[key].failure
    assert result["east"].score is not None
    # Exactly zero corrected values are valid measurements.
    zero = Quantity.from_responses(
        np.zeros(6) * u.m, {Source("independent", True): np.eye(6)}
    )
    folds = _regional_holdout((ObservationVector(IDS, zero), META), pred, **kw)
    assert folds["east"].score.aggregate_rms[1].m_as(u.m) == 0


@pytest.mark.parametrize("problem", ["station", "ancestor"])
def test_reused_identity_across_regions_fails_affected_folds(problem):
    obs, pred, kw, _ = example()
    rows = kw["rows"].copy()
    old = list(rows[2])
    index = 1 if problem == "station" else 2
    old[index] = rows[0][index]
    rows[2] = tuple(old)
    result = _regional_holdout(obs, pred, **(kw | {"rows": rows}))
    assert result["west"].failure and result["east"].failure
    assert result["north"].failure is None


@pytest.mark.parametrize(
    "override",
    [
        {"provenance_complete": None},
        {"prior_training": None},
        {"strata": ("west", "west", "north")},
        {"strata": ("west", "east")},
    ],
)
def test_invalid_partition_declarations(override):
    obs, pred, kw, _ = example()
    with pytest.raises(ValueError):
        _regional_holdout(obs, pred, **(kw | override))


def test_insufficient_training_and_masked_records_are_never_filled():
    obs, pred, kw, _ = example()
    small = tuple("abc")
    rows = kw["rows"][:3]
    opts = kw | {"rows": rows, "strata": STRATA[:2]}
    folds = _regional_holdout(
        (obs[0].take(small), META), (pred[0].take(small), META), **opts
    )
    assert folds["west"].failure and folds["west"].fit is None
    assert folds["east"].fit is not None
    masked = obs[0].with_mask([True, False, False, False, False, False])
    folds = _regional_holdout((masked, META), pred, **kw)
    assert all(f.fit is None and f.score is None and f.failure for f in folds.values())


def test_singular_covariance_and_incompatible_datum_not_scored():
    obs, pred, kw, _ = example()
    q = Quantity.from_responses(
        np.arange(6.0) * u.m, {Source("only common", True): np.ones((6, 1))}
    )
    folds = _regional_holdout((ObservationVector(IDS, q), META), pred, **kw)
    assert all(f.fit is None and f.score is None and f.failure for f in folds.values())
    with pytest.raises(ValueError, match="conventions"):
        _regional_holdout(obs, (pred[0], (*META[:4], "other datum")), **kw)


def test_unequal_training_weights_and_holdout_source_covariance():
    obs, pred, kw, _ = example()
    # Training for west: c,d,e,f have diagonal covariance (1,4,1,4).
    # Hence exact normalized inverse-variance gain = (0.4,0.1,0.4,0.1).
    # Shared effect has response 3 m on held and 1 m on training; net 2 m.
    source = Source("shared effect", True)
    q = Quantity.from_responses(
        np.arange(1, 12, 2) * u.m,
        {
            Source("independent", True): np.diag([2, 3, 1, 2, 1, 2]),
            source: np.array([[3.0], [3.0], [1.0], [1.0], [1.0], [1.0]]),
        },
    )
    west = _regional_holdout((ObservationVector(IDS, q), META), pred, **kw)["west"]
    assert west.fit.offset.nominal.m_as(u.m) == pytest.approx(7.4, abs=ATOL, rel=0)
    np.testing.assert_allclose(west.fit.gain, [[0.4, 0.1, 0.4, 0.1]], atol=ATOL, rtol=0)
    shifted = west.fit.held_out_residuals.values
    np.testing.assert_allclose(
        shifted.responses[source].toarray(), [[2], [2]], atol=ATOL, rtol=0
    )
    # Offset variance from independent sources = 1 / sum(w_inverse) = 0.4.
    # The remaining shared contribution = 4. Thus add 4.4 to both axes.
    np.testing.assert_allclose(
        shifted.covariance(shifted).m_as(u.m**2),
        np.diag([4, 9]) + 4.4,
        atol=ATOL,
        rtol=0,
    )
    assert west.score.pooled["common"][0]["raw_rms"].m_as(u.m) == pytest.approx(
        np.sqrt(5), abs=ATOL, rel=0
    )


def test_withheld_values_do_not_enter_their_own_training_estimate():
    obs, pred, kw, _ = example()
    before = _regional_holdout(obs, pred, **kw)
    vector, meta = obs
    delta = np.array([10.0, -7.0, 0.0, 0.0, 0.0, 0.0])
    shifted = Quantity.from_responses(
        vector.values.nominal + delta * u.m, vector.values.responses
    )
    after = _regional_holdout((ObservationVector(IDS, shifted), meta), pred, **kw)

    first = before["west"].fit
    second = after["west"].fit
    np.testing.assert_array_equal(first.gain, second.gain)
    assert first.offset.nominal == second.offset.nominal
    np.testing.assert_allclose(
        (
            second.held_out_residuals.values.nominal
            - first.held_out_residuals.values.nominal
        ).m_as(u.m),
        delta[:2],
        rtol=0,
        atol=ATOL,
    )
    # The other folds train on both modified observations, with gain 1/4.
    for region in ("east", "north"):
        difference = (
            after[region].fit.offset.nominal - before[region].fit.offset.nominal
        )
        assert difference.m_as(u.m) == pytest.approx(0.75, abs=ATOL, rel=0)
