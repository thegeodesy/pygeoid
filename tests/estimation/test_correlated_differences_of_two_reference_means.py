import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._window_contrasts import _window_contrasts
from pygeoid.models import GravityModel


def _model():
    return GravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0]),
    )


def _inputs(left=(1, 2, 1, 0, 0), right=(0, 1, 1, 2, 0), calibration=8.0):
    m = _model()
    ids = ("jan", "feb", "mar", "apr", "excluded")
    rows = [(key, m, a, b) for key, a, b in zip(ids, left, right, strict=True)]
    rows.insert(1, ("gap", None, 0, 0))
    # Two coefficient rows, independent month sources plus one shared mode.
    modes = np.column_stack(
        [np.eye(10), np.tile([calibration, -calibration / 2], 5)]
    ).reshape(5, 2, 11)
    responses = dict(zip(ids, modes, strict=True)) | {"gap": None}
    sources = tuple(range(10)) + ("calibration",)
    return rows, responses, sources, modes


def _solve(left=(1, 2, 1, 0, 0), right=(0, 1, 1, 2, 0), **kwargs):
    rows, responses, sources, modes = _inputs(
        left, right, kwargs.pop("calibration", 8.0)
    )
    options = dict(
        gap_policy="skip", sources=sources, formal=np.eye(11), calibrated=None
    )
    return _window_contrasts(rows, responses, [1, 0], **(options | kwargs)), modes


@pytest.mark.parametrize(
    "left,right",
    [
        ((1, 2, 1, 0, 0), (0, 1, 1, 2, 0)),  # partial overlap
        ((1, 2, 1, 0, 0), (2, 4, 2, 0, 0)),  # identical normalised windows
        ((1, 1, 0, 0, 0), (0, 0, 1, 1, 0)),  # disjoint support
    ],
)
def test_joint_covariance_and_exclusion(left, right):
    cov = np.diag(np.arange(1.0, 12.0))
    cov[0, 6] = cov[6, 0] = 0.5
    cov[2, 10] = cov[10, 2] = -0.25
    result, modes = _solve(left, right, formal=cov, calibrated=2 * cov)
    a, b = np.array(left) / sum(left), np.array(right) / sum(right)
    transform = np.kron(np.stack([a, b, a - b]), np.eye(2))
    j = transform @ modes[:, ::-1, :].reshape(10, 11)
    expected = j @ cov @ j.T
    assert result["ids"] == ("jan", "gap", "feb", "mar", "apr", "excluded")
    assert result["live"] == ("jan", "feb", "mar", "apr", "excluded")
    assert result["rows"] == tuple(
        (name, index) for name in ("left", "right", "contrast") for index in (1, 0)
    )
    np.testing.assert_array_equal(result["response"], j)
    np.testing.assert_array_equal(j[:, 8:10], 0)  # excluded month
    np.testing.assert_array_equal(j[-2:, -1], 0)  # common calibration
    # Direct joint covariance versus factorisation: 128 eps times the
    # relevant covariance scale allows small binary64 matrix-product errors.
    eps = 128 * np.finfo(float).eps
    for name, target in (("formal", expected), ("calibrated", 2 * expected)):
        actual = result[name]
        np.testing.assert_allclose(
            actual, target, atol=eps * abs(target).max(), rtol=eps
        )
        block = target[-2:, -2:]
        np.testing.assert_allclose(
            actual[-2:, -2:], block, atol=eps * abs(block).max(), rtol=eps
        )
    if np.array_equal(a, b):
        np.testing.assert_array_equal(result["response"][-2:], 0)
        np.testing.assert_array_equal(result["formal"][-2:], 0)
        np.testing.assert_array_equal(result["formal"][:, -2:], 0)


def test_unresolved_shared_calibration_cancels_with_nonbinary_weights():
    cov = np.eye(11)
    cov[-1, -1] = np.nan
    result, _ = _solve(
        (1, 2, 0, 0, 0),
        (0, 2, 3, 0, 0),
        calibration=2.0**60,
        formal=None,
        calibrated=cov,
    )
    assert result["formal"] is None
    assert np.isnan(result["calibrated"][:4, :4]).all()
    np.testing.assert_array_equal(result["response"][-2:, -1], 0)
    assert np.isfinite(result["calibrated"][-2:, -2:]).all()
    # Unknown active unshared source must not be silently zeroed.
    cov[0, 0] = np.nan
    result, _ = _solve(formal=cov)
    assert np.isnan(result["formal"][-1, -1])
    assert np.isfinite(result["formal"][-2, -2])


def test_invalid_inputs():
    rows, responses, sources, _ = _inputs()
    opts = dict(gap_policy="skip", sources=sources, formal=np.eye(11), calibrated=None)
    for args, overrides in (
        ((rows, responses, [True]), {}),
        ((rows, responses, [0, 0]), {}),
        ((rows, responses, [2]), {}),
        ((rows, responses | {"gap": np.zeros((2, 11))}, [0]), {}),
        ((rows, responses | {"jan": None}, [0]), {}),
        ((rows, responses, [0]), {"gap_policy": "reject"}),
        ((rows, responses, [0]), {"sources": sources[:-1]}),
        ((rows, responses, [0]), {"formal": np.diag([-1] + [1] * 10)}),
    ):
        with pytest.raises(ValueError):
            _window_contrasts(*args, **(opts | overrides))
    with pytest.raises(ValueError, match="No reference support"):
        _solve(right=(0, 0, 0, 0, 0))
