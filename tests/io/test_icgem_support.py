from io import BytesIO

import numpy as np
import pytest
from thegeodesy.numerics import harmonic_index, harmonic_size

from pygeoid.io._coefficient_presence import _validate_presence
from pygeoid.io._icgem import _lines, _scan_rows


def _scan(records, n, omitted=()):
    seen = np.zeros(harmonic_size(int(n)), dtype=bool)
    starts = [harmonic_index(k, 0) for k in range(int(n) + 1)]
    list(_scan_rows(_lines(BytesIO(records)), int(n), set(omitted), 2, seen, starts))
    return seen


def test_support():
    # Degree 3 omitted alongside 1. Degree 2 rows are rearranged.
    rows = [b"gfc 2 2 0 0", b"gfc 0 0 0 0", b"gfc 2 0 1 0", b"gfc 2 1 0 0"]
    for rs in (rows, rows[::-1]):
        mask = _scan(b"\n".join(rs), 3, (1, 3))
        np.testing.assert_array_equal(
            mask, [True, False, False, True, True, True, False, False, False, False]
        )
        assert _validate_presence(mask, 3, zero_degrees=(3, 1)) == (1, 3)
    for omitted in ((1, 1), (0,), (1, 2, 3)):
        with pytest.raises(ValueError):
            _validate_presence(mask, 3, zero_degrees=omitted)
    with pytest.raises(ValueError, match="Missing C00"):
        _validate_presence(
            _scan(b"\n".join([rows[0], *rows[2:]]), 3), 3, zero_degrees=(1, 3)
        )
    with pytest.raises(ValueError, match="Incomplete degree 2"):
        _validate_presence(_scan(b"\n".join(rows[1:]), 3), 3, zero_degrees=(1, 3))
    with pytest.raises(ValueError, match="Duplicate"):
        _scan(b"\n".join(rows + [rows[0]]), 3)
    with pytest.raises(ValueError, match="excluded"):
        _scan(b"\n".join(rows + [b"gfc 1 0 0 0"]), 3, (1, 3))


def test_narrow():
    n = np.int8(127)
    seen = _scan(b"gfc 0 0 1 0\ngfc 127 127 0 0", n)
    assert np.flatnonzero(seen).tolist() == [0, 8255]
    with pytest.raises(ValueError, match="Incomplete degree 127"):
        _validate_presence(seen, n, zero_degrees=range(1, 127))
