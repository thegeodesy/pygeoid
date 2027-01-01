import numpy as np
import pytest
from scipy.integrate import quad

from pygeoid.models._mean_factors import _mean_segments


def test_segments():
    rows = [(0, 1, "constant", 2, 0, None), (1, 3, "cosine", 4, 1, 1.5)]
    mean, coverage, w = _mean_segments(rows, start=0, end=3)
    expected = (2 + quad(lambda t: 4 * np.cos(2 * np.pi * (t - 1) / 1.5), 1, 3)[0]) / 3
    assert mean == pytest.approx(expected, abs=1e-14)
    assert coverage == 1
    assert _mean_segments(rows, start=0, end=4)[1] == 0.75
    with pytest.raises(ValueError):
        _mean_segments(rows + rows, start=0, end=3)


def test_joint_terms_and_uncovered_gap():
    rows = [
        (2, 4, "linear", 3, 2, None),
        (0, 1, "constant", 5, 0, None),
        (2, 4, "constant", 1, 2, None),
        (2, 4, "sine", 7, 2, 1),
    ]
    average, coverage, weights = _mean_segments(rows, start=0, end=4)
    assert coverage == 0.75
    assert average == pytest.approx(13 / 3)
    np.testing.assert_array_equal(weights, [2 / 3, 1 / 3, 2 / 3, 0])
    with pytest.raises(ValueError):
        _mean_segments(rows + [(1, 3, "constant", 1, 1, None)], start=0, end=4)


def test_narrow_window():
    tiny = np.nextafter(0.0, 1.0)
    assert (
        _mean_segments([(0, tiny, "constant", 0.25, 0, None)], start=0, end=tiny)[0]
        == 0.25
    )
