import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._basin_reference import _basin_reference


def _example(policy="monthly", extra=False):
    rows = [
        ("a", [2, 10] * u.mm, [False, False]),
        ("b", [6, np.nan] * u.mm, [False, True]),
        ("c", [4, 18] * u.mm, [False, False]),
    ]
    modes = {
        "a": {"s": [1, 3] * u.mm, "common": [2, -1] * u.mm},
        "b": {"s": [-2, np.nan] * u.mm, "common": [2, np.nan] * u.mm},
        "c": {"s": [2, -1] * u.mm, "common": [2, -1] * u.mm},
    }
    weights = {"a": 1, "b": 2, "c": 1}
    if extra:
        rows.extend(
            [("zero", [np.nan, np.nan] * u.mm, [True, True]), ("gap", None, None)]
        )
        modes["zero"] = {
            "s": [np.nan, np.nan] * u.mm,
            "common": [np.nan, np.nan] * u.mm,
        }
        weights.update(zero=0, gap=0)
    opts = dict(
        cell_ids=("x", "y"),
        minimum_coverage=0,
        unit=u.mm,
        policy=policy,
        source_names=("s", "common"),
        modes=modes,
        reference_weights=weights,
    )
    return rows, opts


def test_changing_support_dense_oracle():
    rows, opts = _example(extra=True)
    out = _basin_reference(rows, [1, 3] * u.m**2, [1, 1], **opts)
    # Flatten active observations as (a,x), (a,y), (b,x), (c,x), (c,y).
    # Each cellwise reference is normalised over its observed months only.
    x = np.array([2, 10, 6, 4, 18])
    s = np.array([[1, 2], [3, -1], [-2, 2], [2, 2], [-1, -1]])
    p = np.array([[0.25, 0.75, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0.25, 0.75]])
    tc = np.array(
        [
            [0.25, 0, 0.5, 0.25, 0],
            [0, 0.5, 0, 0, 0.5],
            [0.25, 0, 0.5, 0.25, 0],
            [0.25, 0, 0.5, 0.25, 0],
            [0, 0.5, 0, 0, 0.5],
        ]
    )
    tb = np.eye(3) - np.ones((3, 1)) * np.array([0.25, 0.5, 0.25])
    for name, operator in (
        ("cell_first", p @ (np.eye(5) - tc)),
        ("basin_first", tb @ p),
        ("difference", p @ (np.eye(5) - tc) - tb @ p),
    ):
        actual = out[name]
        np.testing.assert_allclose(
            actual.values.m_as(u.mm), operator @ x, atol=2e-14, rtol=0
        )
        np.testing.assert_allclose(
            actual.responses.m_as(u.mm), operator @ s, atol=2e-14, rtol=0
        )
        r = operator @ s
        np.testing.assert_allclose(
            actual.covariance.m_as(u.mm**2), r @ r.T, atol=2e-14, rtol=0
        )
    assert out["raw"].monthly["zero"][0] is None
    assert out["raw"].monthly["gap"] is None
    assert out["cell_first"].months == ("a", "b", "c")
    assert np.all(out["cell_first"].responses.m_as(u.mm)[:, 1] == 0)
    assert np.any(out["basin_first"].responses.m_as(u.mm)[:, 1] != 0)


def test_fixed_intersection_commutes_and_missing_reference_cell():
    rows, opts = _example("intersection")
    out = _basin_reference(rows, [1, 3] * u.m**2, [1, 1], **opts)
    np.testing.assert_array_equal(out["difference"].values.m_as(u.mm), 0)
    np.testing.assert_array_equal(out["difference"].responses.m_as(u.mm), 0)
    rows, opts = _example()
    opts["reference_weights"] = {"a": 0, "b": 1, "c": 0}
    out = _basin_reference(rows, [1, 3] * u.m**2, [1, 1], **opts)
    assert out["cell_reference_missing"] == ("a", "c")
    assert out["difference"].months == ("b",)
    assert out["basin_first"].months == ("a", "b", "c")


@pytest.mark.parametrize(
    "invalid", [{"a": 1, "b": 2}, {"a": 1, "b": -2, "c": 1}, {"a": 0, "b": 0, "c": 0}]
)
def test_invalid_reference_weights(invalid):
    rows, opts = _example()
    opts["reference_weights"] = invalid
    with pytest.raises(ValueError):
        _basin_reference(rows, [1, 3] * u.m**2, [1, 1], **opts)


def test_large_offsets_cancel_before_rounding_fixed_support():
    # Averaging each map first loses the second map's 1 mm increment
    # because it is half the spacing between adjacent binary64 values.
    offset = float(2**53)
    x = [offset, offset] * u.mm
    y = [offset, offset + 2] * u.mm
    rows = [("a", x, [False] * 2), ("b", y, [False] * 2)]
    out = _basin_reference(
        rows,
        [1, 1] * u.m**2,
        [1, 1],
        cell_ids=("x", "y"),
        minimum_coverage=1,
        unit=u.mm,
        policy="monthly",
        source_names=("s",),
        modes={"a": {"s": x}, "b": {"s": y}},
        reference_weights={"a": 1, "b": 1},
    )
    for route in ("cell_first", "basin_first"):
        np.testing.assert_array_equal(out[route].values.m_as(u.mm), [-0.5, 0.5])
        np.testing.assert_array_equal(
            out[route].covariance.m_as(u.mm**2), [[0.25, -0.25], [-0.25, 0.25]]
        )
    np.testing.assert_array_equal(out["difference"].responses.m_as(u.mm), 0)


@pytest.mark.parametrize("weight", [[1], np.finfo(float).smallest_subnormal])
def test_temporal_weights_must_be_scalar_and_representable(weight):
    rows, opts = _example()
    opts["reference_weights"]["a"] = weight
    with pytest.raises(ValueError):
        _basin_reference(rows, [1, 3] * u.m**2, [1, 1], **opts)


def test_nonzero_centred_source_cannot_report_zero_variance():
    rows, opts = _example()
    for modes in opts["modes"].values():
        for key in modes:
            modes[key] = modes[key] * 1e-200
    with pytest.raises(ValueError):
        _basin_reference(rows, [1, 3] * u.m**2, [1, 1], **opts)
