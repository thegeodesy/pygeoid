import numpy as np
import pytest

from pygeoid.models._degree_taper import _degree_taper


def test_taper():
    n, w = _degree_taper(1, 7, cutoff=2, transition_width=4)
    np.testing.assert_array_equal(n, np.arange(1, 8))
    np.testing.assert_array_equal(w, [1, 1, 225 / 256, 9 / 16, 49 / 256, 0, 0])
    assert np.all(np.diff(w) <= 0)
    np.testing.assert_array_equal(
        _degree_taper(1, 3, cutoff=2, transition_width=0)[1], [1, 1, 0]
    )
    assert _degree_taper(2190, 2190, cutoff=2190, transition_width=0)[1][0] == 1


@pytest.mark.parametrize(
    "first,last,cut,width",
    [(0, 2191, 3, 0), (1, 5, 0, 0), (0, 2, 2, 1), (0, 2, 1, -1), (False, 2, 1, 1)],
)
def test_invalid(first, last, cut, width):
    with pytest.raises(ValueError):
        _degree_taper(first, last, cutoff=cut, transition_width=width)


def test_narrow_integer_endpoints():
    degree, factors = _degree_taper(0, np.uint8(255), cutoff=255, transition_width=0)
    np.testing.assert_array_equal(degree, np.arange(256))
    np.testing.assert_array_equal(factors, np.ones(256))
