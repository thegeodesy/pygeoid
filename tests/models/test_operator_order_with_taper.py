import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from pygeoid.models._degree_taper import _degree_taper
from pygeoid.models._operator_composition import _compose_transfers, _TransferStage

KEYS = (
    ("C", 1, 0),
    ("C", 1, 1),
    ("S", 1, 1),
    ("C", 2, 0),
    ("C", 2, 1),
    ("S", 2, 1),
    ("C", 2, 2),
    ("S", 2, 2),
)
BAND = (1, 2)


def stages(diagonal=False):
    # Real gentle taper: cutoff 1, width 2, factor degree 2 = (1-1/4)^2.
    _, weights = _degree_taper(1, 3, cutoff=1, transition_width=2)
    d = _TransferStage.degree(KEYS, band=BAND, factors=weights[:2], identity="taper")
    a = np.eye(8)
    a[1, 1], a[4, 4] = 2, 1
    if not diagonal:
        a[1, 4], a[4, 1] = -3, 4
    return d, _TransferStage(csr_matrix(a), KEYS, KEYS, BAND, "coupled")


def test_cross_degree_taper_order_and_exact_transpose_products():
    d, a = stages()
    ad = _compose_transfers(d, a, prior=())
    da = _compose_transfers(a, d, prior=())
    # Coupled C11,C21 block, independent hand algebra:
    # AD = [[2,-27/16],[4,9/16]], DA = [[2,-3],[9/4,9/16]]
    x = np.zeros(8)
    x[[1, 4]] = [2, -4]
    w = np.zeros(8)
    w[[1, 4]] = [3, -2]
    for op, forward, transpose, impulses in [
        (ad, [43 / 4, 23 / 4], [-2, -99 / 16], [[2, -27 / 16], [4, 9 / 16]]),
        (da, [16, 9 / 4], [3 / 2, -81 / 8], [[2, -3], [9 / 4, 9 / 16]]),
    ]:
        expected = np.zeros(8)
        expected[[1, 4]] = forward
        np.testing.assert_array_equal(op.matrix @ x, expected)
        expected = np.zeros(8)
        expected[[1, 4]] = transpose
        np.testing.assert_array_equal(op.matrix.T @ w, expected)
        for i, impulse in zip((1, 4), impulses, strict=True):
            test = np.zeros(8)
            test[i] = 1
            expected = np.zeros(8)
            expected[[1, 4]] = impulse
            np.testing.assert_array_equal(op.matrix.T @ test, expected)
        assert w @ (op.matrix @ x) == (op.matrix.T @ w) @ x
    assert ad.history[0].identity == "taper"
    assert da.history[0].identity == "coupled"


def test_diagonal_control_commutes_in_forward_and_transpose():
    d, a = stages(diagonal=True)
    ad = _compose_transfers(d, a, prior=())
    da = _compose_transfers(a, d, prior=())
    reference = diags([1, 2, 1, 9 / 16, 9 / 16, 9 / 16, 9 / 16, 9 / 16])
    np.testing.assert_array_equal(ad.matrix.toarray(), reference.toarray())
    np.testing.assert_array_equal(da.matrix.toarray(), reference.toarray())
    w = np.arange(-4, 4)
    np.testing.assert_array_equal(ad.matrix.T @ w, da.matrix.T @ w)
    with pytest.raises(ValueError, match="history"):
        _compose_transfers(d, a, prior=("earlier",))
