import pytest

from pygeoid.io._validity_windows import _validity_windows


def test_windows():
    a, b, c = "20240228.2359", "20240229.0000", "20240301.0000"
    rows = [((2, 1), b, c), ((2, 0), a, b), ((2, 1), a, b)]
    result = _validity_windows(rows, b)
    assert result[(2, 1)] == (((a, b), (b, c)), (b, c))
    assert result[(2, 0)][1] is None
    for r in (rows + [((2, 1), a, b)], [((2, 0), a, a)], [((2, 0), "20240229", c)]):
        with pytest.raises(ValueError):
            _validity_windows(r, b)


def test_separate_gaps_and_invalid_identity():
    a, b, c, d = (f"20230{m}01.0000" for m in range(1, 5))
    assert _validity_windows([((2, 2), c, d), ((2, 2), a, b)], b)[2, 2][1] is None
    for bad in [(1, 2), (True, 0), (2, -1)]:
        with pytest.raises(ValueError):
            _validity_windows([(bad, a, b)], a)
