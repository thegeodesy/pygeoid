from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix, eye

from pygeoid.models._operator_composition import _compose_transfers, _TransferStage

KEYS = (("C", 0, 0), ("C", 1, 0), ("C", 1, 1), ("S", 1, 1))
BAND = (0, 1)


def stage(matrix, identity, inputs=KEYS, outputs=KEYS):
    return _TransferStage(csr_matrix(matrix), inputs, outputs, BAND, identity)


def test_degree_order_noncommute_and_intermediate_permutation():
    # Distinct degree factors do not commute with cross-degree mixing.
    d = _TransferStage.degree(KEYS, band=BAND, factors=[2, 3], identity="degree")
    a = np.array([[1, 2, 0, 0], [4, 1, 0, 0], [0, 0, 1, 2], [0, 0, 3, 1]])
    order = KEYS[::-1]
    mixed = stage(a[:, ::-1], "anisotropic", inputs=order)
    first = _compose_transfers(d, mixed, prior=())
    second = _compose_transfers(mixed, d, prior=())
    x = np.arange(1, 5)
    np.testing.assert_array_equal(first.matrix @ x, [14, 14, 33, 39])
    np.testing.assert_array_equal(second.matrix @ x[::-1], [10, 18, 33, 39])
    assert tuple(r.identity for r in first.history) == ("degree", "anisotropic")
    assert first.history[1].input_order == order
    assert first.history[0].output_order == KEYS
    assert all(r.band == BAND for r in first.history)
    assert tuple(r.identity for r in second.history) == ("anisotropic", "degree")
    assert first.matrix.format == "csr"


def test_signed_cancellation_and_tiny_nonzero_dependency():
    a = stage([[1, 2, 0, 0], [1, 3, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "a")
    b = stage([[1, -1, 0, 0], [1, -1 + 2**-52, 0, 0], [0] * 4, [0, 0, 0, 1]], "b")
    result = _compose_transfers(a, b, prior=())
    support = result.support(available=[False, True, False, True], requested=KEYS)
    assert support.required == ((KEYS[1],), KEYS[:2], (), (KEYS[3],))
    assert support.unavailable == ((), (KEYS[0],), (), ())
    assert result.matrix[1, 0] == 2**-52
    result.support(
        available=[False, True, False, True],
        requested=(KEYS[0],),
        retained=[False, True, False, True],
    )
    with pytest.raises(ValueError, match="truncation"):
        result.support(
            available=[False, True, False, True],
            requested=(KEYS[1],),
            retained=[False, True, False, True],
        )


def test_duplicate_coordinates_and_invalid_contracts():
    a = stage(eye(4), "a")
    b = replace(
        a,
        identity="b",
        matrix=coo_matrix(([1e16, 1.0, -1e16], ([0, 0, 0], [0, 0, 0])), shape=(4, 4)),
    )
    assert _compose_transfers(a, b, prior=()).matrix[0, 0] == 1
    for invalid in (
        replace(b, band=(1, 1)),
        replace(b, input_order=(KEYS[0],) * 4),
        replace(b, identity="a"),
        replace(b, matrix=csr_matrix(np.full((4, 4), np.nan))),
        replace(b, matrix=np.eye(4)),
    ):
        with pytest.raises(ValueError):
            _compose_transfers(a, invalid, prior=())
    with pytest.raises(ValueError, match="history"):
        _compose_transfers(a, b, prior=("earlier",))


def test_nonrepresentable_weight_is_not_silent_zero():
    a = stage(eye(4) * 1e-200, "a")
    b = stage(eye(4) * 1e-200, "b")
    with pytest.raises(ValueError, match="Unrepresentable"):
        _compose_transfers(a, b, prior=())
