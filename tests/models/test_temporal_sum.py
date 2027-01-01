import numpy as np
import pytest

from pygeoid.models._temporal_factors import _temporal_sum


def test_sum():
    terms = [
        ("constant", [1, 2], 2000, None),
        ("constant", [-1e16, 1e16], 2000, None),
        ("linear", [2, -2], 2000, None),
        ("cosine", [3, 4], 2000, 2),
    ]
    v, f = _temporal_sum([1e16, -1e16], terms, year=2000)
    np.testing.assert_array_equal(v, [4, 6])
    np.testing.assert_array_equal(f, [1, 1, 0, 1])
    v, f = _temporal_sum([0, 0], [("sine", [2, 3], 2000, 4)], year=2001)
    np.testing.assert_allclose(v, [2, 3], atol=1e-15)
    with pytest.raises(ValueError):
        _temporal_sum([0, 0], [("sine", [1], 2000, 1)], year=2001)


def test_unrepresentable_response():
    with pytest.raises(ValueError):
        _temporal_sum([0, 0], [("linear", [1e308, 1], 0, None)], year=2)
