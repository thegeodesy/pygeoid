import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._benchmark_modes import _benchmark_modes


def test_signed_joint_and_contrast():
    ids = ("a", "b", "c", "d")
    conv = ("F", "epoch", "zero-tide", "geoid", "datum")
    obs_source = Source("common observation", True)
    model_source = Source("common model", True)
    separate = Source("left only", True)
    obs = ObservationVector(
        ids,
        Quantity.from_responses(
            [2, 4, 8, 9] * u.m, {obs_source: np.array([[1], [2], [3], [4]])}
        ),
    )
    left = ObservationVector(
        ids[::-1],
        Quantity.from_responses(
            [7, 6, 2, 1] * u.m,
            {
                model_source: np.array([[3], [3], [1], [2]]),
                separate: np.array([[0], [0], [0.5], [-1]]),
            },
        ),
        (False, True, False, False),
    )
    right = ObservationVector(
        ids,
        Quantity.from_responses(
            [100, 300, 700, 800] * u.cm,
            {model_source: np.array([[100], [-100], [0], [0]])},
        ),
    )
    rows = [(key, key, [], "held", True, True, True) for key in ids]
    kw = dict(
        rows=rows,
        training=["d"],
        withheld_strata=["held"],
        training_complete=True,
        kind="orthometric-geoid",
        conventions=conv,
    )
    result = _benchmark_modes((obs, conv), (left, conv), (right, conv), **kw)
    assert result.ids == ids and result.active_ids == ("a", "b")
    assert result.eligible.tolist() == [True, True, False, False]
    assert result.reasons == (
        (),
        (),
        ("left prediction masked",),
        ("training overlap",),
    )
    np.testing.assert_array_equal(result.joint.nominal.m_as(u.m), [1, 2, 1, 1, 0, 1])
    # Independent explicit signed 6x3 matrix, rows in residual/contrast
    # order; columns common obs, shared model and separate left mode.
    R = np.array(
        [[1, -2, 1], [2, -1, -0.5], [1, -1, 0], [2, 1, 0], [0, -1, 1], [0, -2, -0.5]]
    )
    assert result.covariance.units == u.m**2
    np.testing.assert_array_equal(result.covariance.magnitude, R @ R.T)
    np.testing.assert_array_equal(
        result.joint.responses[obs_source].toarray().ravel(), R[:, 0]
    )
    assert result.covariance.magnitude[0, 1] != 0
    for invalid in (
        ((obs, conv), (left, conv), (right, ("G", *conv[1:]))),
        ((obs, conv), (left, conv), (right.take(["a", "b"]), conv)),
        ((obs.with_mask([True] * 4), conv), (left, conv), (right, conv)),
    ):
        with pytest.raises(ValueError):
            _benchmark_modes(*invalid, **kw)
    unknown = Source("unresolved", False)
    unresolved = ObservationVector(
        ids, Quantity.from_responses([2, 4, 8, 9] * u.m, {unknown: np.ones((4, 1))})
    )
    with pytest.raises(ValueError, match="Unknown covariance"):
        _benchmark_modes((unresolved, conv), (left, conv), (right, conv), **kw)
