import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.analysis import RankError
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._held_out_bias import _held_out_bias

META = ("F", "epoch-2026", "zero-tide", "geoid", "datum")
TRAIN = ("a", "b", "c")
HELD = ("x", "y")


def vector(ids, nominal, responses=None):
    q = Quantity.from_responses(np.asarray(nominal) * u.m, responses or {})
    return ObservationVector(ids, q), META


def row(id, stratum):
    return (
        id,
        "station-" + id,
        ("parent-" + id, "ancestor-" + id),
        stratum,
        True,
        True,
        True,
    )


def setup():
    train_source = Source("train independent", True)
    held_source = Source("held independent", True)
    common = Source("shared calibration", True)
    model = Source("shared model", True)
    a = np.array([[1.0], [1.0], [1.0]])
    b = np.array([[0.5], [-0.25], [0.75]])
    noise = np.diag([1.0, 2.0, 1.5])
    h_noise = np.diag([0.8, 1.2])
    h_common = np.ones((2, 1))
    h_model = np.array([[0.1], [-0.6]])
    # Observed GNSS-minus-levelled heights, predictions reverse label order.
    to = vector(TRAIN, [3, 6, 7], {train_source: noise, common: a})
    tp = vector(TRAIN[::-1], [4, 2, 2], {model: b[::-1]})
    ho = vector(HELD, [8, -1], {held_source: h_noise, common: h_common})
    hp = vector(HELD[::-1], [2, 1], {model: h_model[::-1]})
    kw = dict(
        offset_id="datum shift",
        training_rows=[row(k, "train") for k in TRAIN],
        held_out_rows=[row(k, "held") for k in HELD],
        prior_training=["earlier calibration observation"],
        withheld_strata=["held"],
        training_complete=True,
        held_out_complete=True,
        kind="orthometric-geoid",
        conventions=META,
    )
    # Common independent basis of all source directions, explicitly signed.
    r = np.column_stack((noise, np.zeros((3, 2)), a, -b))
    s = np.column_stack((np.zeros((2, 3)), h_noise, h_common, -h_model))
    return to, tp, ho, hp, kw, r, s, common


def test_training_only_gls_and_independent_dense_covariance():
    to, tp, ho, hp, kw, r, s, common = setup()
    out = _held_out_bias(to, tp, ho, hp, **kw)
    y = np.array([1.0, 4.0, 3.0])
    z = np.array([7.0, -3.0])
    cov = r @ r.T
    w = np.linalg.solve(cov, np.ones(3))
    w /= w.sum()
    shift = w @ y
    assert out.offset_id == "datum shift"
    assert out.training_raw.ids == TRAIN and out.held_out_raw.ids == HELD
    np.testing.assert_array_equal(out.training_raw.values.nominal.m_as(u.m), y)
    np.testing.assert_array_equal(out.held_out_raw.values.nominal.m_as(u.m), z)
    assert out.offset.nominal.m_as(u.m) == pytest.approx(shift, abs=2e-14, rel=0)
    np.testing.assert_allclose(out.gain, w[None, :], atol=2e-14, rtol=0)
    np.testing.assert_allclose(
        out.training_residuals.values.nominal.m_as(u.m), y - shift, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        out.held_out_residuals.values.nominal.m_as(u.m), z - shift, atol=2e-14, rtol=0
    )
    # Retain covariance shared across training and validation. Independent
    # block calculation is R_h - 1 w^T R_t, not C_h + Var(offset) only.
    expected = s - np.ones((2, 1)) @ (w[None, :] @ r)
    covariance = expected @ expected.T
    actual = out.held_out_residuals.values
    np.testing.assert_allclose(
        actual.covariance(actual).m_as(u.m**2), covariance, atol=3e-14, rtol=2e-14
    )
    assert np.max(abs(actual.responses[common].toarray())) < 2e-14
    independent_only = s @ s.T + (w @ cov @ w)
    assert not np.allclose(covariance, independent_only)
    # Changing validation values cannot refit the offset.
    altered = vector(HELD, [1e6, -2e6], ho[0].values.responses)
    other = _held_out_bias(to, tp, altered, hp, **kw)
    assert other.offset.nominal.m_as(u.m) == out.offset.nominal.m_as(u.m)
    np.testing.assert_array_equal(other.gain, out.gain)


@pytest.mark.parametrize(
    "change",
    [
        {"training_complete": None},
        {"held_out_complete": False},
        {"prior_training": None},
        {"withheld_strata": ["train", "held"]},
        {"withheld_strata": ["other"]},
    ],
)
def test_unknown_or_unwithheld_provenance(change):
    to, tp, ho, hp, kw, *_ = setup()
    with pytest.raises(ValueError):
        _held_out_bias(to, tp, ho, hp, **(kw | change))


@pytest.mark.parametrize(
    "changes",
    [
        {"station": "station-a"},
        {"ancestors": ("ancestor-b",)},  # transitively inherited overlap
        {"ancestors": ("earlier calibration observation",)},
        {"ancestors": ()},
        {"ancestors": ("unknown",)},
        {"station": " station-a"},
        {"ancestors": None},
        {"epoch": None},
        {"datum": False},
    ],
)
def test_overlap_and_missing_lineage(changes):
    to, tp, ho, hp, kw, *_ = setup()
    old = dict(
        zip(
            ("id", "station", "ancestors", "stratum", "epoch", "datum", "covered"),
            kw["held_out_rows"][0],
            strict=True,
        )
    )
    changed = old | changes
    held = [tuple(changed.values()), kw["held_out_rows"][1]]
    with pytest.raises(ValueError):
        _held_out_bias(to, tp, ho, hp, **(kw | {"held_out_rows": held}))


def test_metadata_and_identity_mismatch():
    to, tp, ho, hp, kw, *_ = setup()
    for invalid in (
        (hp[0], ("F", "epoch-2026", "mean-tide", "geoid", "datum")),
        (hp[0], ("F", "epoch-2026", "zero-tide", "geoid", "other datum")),
        (hp[0].take(["x"]), META),
        (hp[0].with_mask([True, False]), META),
    ):
        with pytest.raises(ValueError):
            _held_out_bias(to, tp, ho, invalid, **kw)
    missing_lineage = kw["training_rows"].copy()
    missing_lineage[1] = ("b", "station-b", [], "train", True, True, True)
    with pytest.raises(ValueError):
        _held_out_bias(to, tp, ho, hp, **(kw | {"training_rows": missing_lineage}))


def test_insufficient_rank_or_unresolved_stochastic_source():
    to, tp, ho, hp, kw, *_ = setup()
    # Only one training observation is not an auditable shift fit.
    with pytest.raises(ValueError, match="Insufficient"):
        _held_out_bias(
            (to[0].take(["a"]), META),
            (tp[0].take(["a"]), META),
            ho,
            hp,
            **(kw | {"training_rows": kw["training_rows"][:1]}),
        )
    # Rank-deficient training covariance cannot be made independent by
    # assigning arbitrary weights. This helper requires positive definite.
    shared = Source("only common", True)
    singular = vector(TRAIN, [1, 2, 3], {shared: np.ones((3, 1))})
    exact = vector(TRAIN, [0, 0, 0])
    with pytest.raises((ValueError, RankError)):
        _held_out_bias(singular, exact, ho, hp, **kw)
    unknown = Source("unresolved", False)
    bad = vector(HELD, [1, 2], {unknown: np.ones((2, 1))})
    with pytest.raises(ValueError, match="lineage"):
        _held_out_bias(to, tp, bad, hp, **kw)
