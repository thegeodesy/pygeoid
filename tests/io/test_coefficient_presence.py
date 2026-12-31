import numpy as np
import pytest

from pygeoid.io._coefficient_presence import _validate_presence


def test_presence():
    mask = np.array([True, False, False, True, True, True])
    before = mask.copy()
    assert _validate_presence(mask, 2, zero_degrees=[1]) == (1,)
    np.testing.assert_array_equal(mask, before)
    mask[-1] = False
    with pytest.raises(ValueError, match="Incomplete degree 2"):
        _validate_presence(mask, 2, zero_degrees=[1])
    with pytest.raises(ValueError, match="Conflicting"):
        _validate_presence(np.ones(6, dtype=bool), 2, zero_degrees=[2])


def test_boundary():
    assert _validate_presence([True], 0, zero_degrees=[]) == ()
    n = 2190
    mask = np.ones((n + 1) * (n + 2) // 2, dtype=bool)
    assert _validate_presence(mask, n, zero_degrees=[]) == ()
    mask[-1] = False
    with pytest.raises(ValueError, match="2190"):
        _validate_presence(mask, n, zero_degrees=[])


@pytest.mark.parametrize(
    "mask, omitted",
    [
        ([False, True, True], []),
        ([True] * 3, [True]),
        ([True] * 3, [1, 1]),
        ([True], []),
        ([1, 1, 1], []),
    ],
)
def test_invalid(mask, omitted):
    with pytest.raises(ValueError):
        _validate_presence(mask, 1, zero_degrees=omitted)


def test_unavailable_presence_and_narrow_degree():
    with pytest.raises(ValueError, match="unavailable"):
        _validate_presence(np.ma.array([True], mask=True), 0, zero_degrees=())
    mask = np.ones(128 * 129 // 2, dtype=bool)
    mask[-1] = False
    with pytest.raises(ValueError, match="Incomplete degree 127"):
        _validate_presence(mask, np.int8(127), zero_degrees=())
