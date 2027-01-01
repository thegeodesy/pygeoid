import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._filter_responses import _filter_responses


def test_nonsymmetric_transpose_and_shared_signed_modes():
    # Singular, nonsymmetric filter coupling C and S on explicit support.
    A = np.array([[1, 2, 0, 0], [0, 3, -1, 0], [0, 0, 0, 0], [0, 0, 0, 0.0]])
    keys = (("C", 2, 0), ("C", 2, 1), ("S", 2, 1), ("C", 2, 2))
    modes = {
        "shared": np.array([1.0, -2, 3, 0]),
        "second": np.array([-2.0, 1, 1, 0]) * u.dimensionless,
    }
    w = np.array([3.0, -4, 2, 0])
    kw = dict(
        ordering=keys,
        operator_ordering=keys,
        observable_ordering=keys,
        mode_ordering=keys,
        active=[True, True, True, False],
        source="synthetic",
        prior_filter=None,
        unit=u.m,
    )
    r = _filter_responses(A, w * 100 * u.cm, modes, **kw)
    assert r.source == "synthetic" and r.ordering == keys and r.mode_ids == tuple(modes)
    np.testing.assert_array_equal(r.transposed.m_as(u.m), [3, -6, 4, 0])
    np.testing.assert_array_equal(r.responses.m_as(u.m), [27, -8])
    x = np.array([2.0, 3, 5, 0])
    for i, v in enumerate(modes.values()):
        mode = v.m_as(u.dimensionless) if hasattr(v, "units") else v
        eps = 0.125  # exactly representable
        direct = (w @ (A @ (x + eps * mode)) - w @ (A @ x)) / eps
        assert r.responses.m_as(u.m)[i] == direct
    R = np.column_stack([modes["shared"], modes["second"].magnitude])
    variance = w @ A @ R @ R.T @ A.T @ w
    assert r.responses.magnitude @ r.responses.magnitude == variance
    assert not np.array_equal(A @ w, r.transposed.magnitude)

    for bad in (
        {"operator_ordering": keys[::-1]},
        {"observable_ordering": keys[::-1]},
        {"mode_ordering": keys[::-1]},
        {"prior_filter": "already"},
        {"unit": u.s},
    ):
        with pytest.raises(ValueError):
            _filter_responses(A, w * u.m, modes, **(kw | bad))
    with pytest.raises(ValueError):
        _filter_responses(A, [3, -4, 2, 1] * u.m, modes, **kw)
    with pytest.raises(ValueError):
        _filter_responses(A, w * u.m, modes | {"bad": [0, 0, 0, 1]}, **kw)
    with pytest.raises(ValueError):
        _filter_responses(A, w * u.m, modes | {"bad": [0, 0, 0, 0] * u.s}, **kw)
