import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._filter_transpose import _filter_transpose

KEYS = (("C", 2, 1), ("C", 0, 0), ("S", 2, 1), ("C", 2, 0))
BLOCKS = (
    ((KEYS[2], KEYS[0]), [[2.0, -1.0], [3.0, 4.0]]),
    ((KEYS[3],), [[-2.0]]),
)
OPTIONS = dict(
    ordering=KEYS,
    observable_ordering=(KEYS[3], KEYS[0]),
    active=[True, False, True, True],
    source="synthetic",
    unit=u.m,
)


def test_block_transpose_full_matrix_and_dot_product():
    # Independent full operator in the declared C/S layout, not block order.
    full = np.array([[4, 0, 3, 0], [0, 0, 0, 0], [-1, 0, 2, 0], [0, 0, 0, -2]])
    w = np.array([3, 0, 0, -2])
    r = _filter_transpose(BLOCKS, [-200, 300] * u.cm, **OPTIONS)
    assert r.source == "synthetic" and r.ordering == KEYS
    pulled = r.transposed.m_as(u.m)
    np.testing.assert_array_equal(pulled, full.T @ w)
    np.testing.assert_array_equal(pulled, [12, 0, 9, 4])
    x = np.array([-2, 0, 5, 4])
    assert pulled @ x == w @ (full @ x) == 37
    assert not np.array_equal(pulled, full @ w)


def test_empty_sensitivity_is_declared_zero_not_missing_operator():
    r = _filter_transpose(BLOCKS, [] * u.m, **(OPTIONS | {"observable_ordering": ()}))
    np.testing.assert_array_equal(r.transposed.m_as(u.m), [0, 0, 0, 0])
    with pytest.raises(ValueError, match="Missing"):
        _filter_transpose(
            BLOCKS[:1], [] * u.m, **(OPTIONS | {"observable_ordering": ()})
        )


@pytest.mark.parametrize(
    "options, match",
    [
        ({"observable_ordering": (KEYS[0], KEYS[0])}, "Duplicate"),
        ({"observable_ordering": (KEYS[0], ("S", 3, 1))}, "support"),
        ({"observable_ordering": (KEYS[0], KEYS[1])}, "unavailable"),
        ({"ordering": (*KEYS[:3], KEYS[0])}, "Duplicate"),
        ({"active": [1, 0, 1, 1]}, "support"),
        ({"observable_ordering": (KEYS[0], ("S", 2, 0))}, "label"),
    ],
)
def test_invalid_sparse_rows(options, match):
    with pytest.raises(ValueError, match=match):
        _filter_transpose(BLOCKS, [-2, 3] * u.m, **(OPTIONS | options))


@pytest.mark.parametrize(
    "blocks",
    [
        BLOCKS[:1],
        (*BLOCKS, BLOCKS[0]),
        (*BLOCKS, ((KEYS[1],), [[1]])),
        (((KEYS[0], KEYS[0]), np.eye(2)), BLOCKS[1]),
        (((KEYS[2], KEYS[0]), [[1, np.inf], [0, 1]]), BLOCKS[1]),
        (((KEYS[2], KEYS[0]), [[1e308, 1e308], [1e308, 1e308]]), BLOCKS[1]),
    ],
)
def test_invalid_blocks(blocks):
    with pytest.raises(ValueError):
        _filter_transpose(blocks, [-2, 3] * u.m, **OPTIONS)
