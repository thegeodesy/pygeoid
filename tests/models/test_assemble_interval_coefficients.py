import pytest

from pygeoid.models._interval_coefficients import _interval_coefficients


def test_duration():
    a = ("a", (0, 1, "constant", 2, 0, None))
    b = ("b", (1, 4, "constant", 6, 0, None))
    z = ("z", (0, 4, "constant", 0, 0, None))
    h, w = _interval_coefficients(0, [([a, b], [z])], start=0, end=4)
    assert h.cosine.tolist() == [5.0]
    assert w[0][0] == (("a", 0.25), ("b", 0.75))
    with pytest.raises(ValueError):
        _interval_coefficients(0, [([a], [z])], start=0, end=4)


def test_gap_not_visible_in_duration_fraction():
    import math

    a = ("a", (0, 0.125, "constant", 1, 0, None))
    b = ("b", (math.nextafter(0.125, 1), 1, "constant", 1, 0, None))
    z = ("z", (0, 1, "constant", 0, 0, None))
    with pytest.raises(ValueError, match="coverage"):
        _interval_coefficients(0, [([a, b], [z])], start=0, end=1)
