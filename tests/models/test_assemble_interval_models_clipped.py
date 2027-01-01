import math

import numpy as np
import pytest

from pygeoid.models._interval_coefficients import _interval_coefficients


def test_clipped_and_repeated_terms():
    # Time is numerical years on one explicit caller scale. Same identity
    # appears for two distinct response terms and also in another coefficient.
    a = ("shared", (1998, 2001, "constant", 2, 1998, None))
    b = ("shared", (1998, 2001, "linear", 3, 2000, None))
    c = ("sine", (2001, 2005, "sine", 4, 2001, 2))
    d = ("cos", (2001, 2005, "cosine", 5, 2002, 4))
    e = ("inactive", (2005, 2006, "constant", 10, 2005, None))
    z = ("declared zero", (1998, 2006, "constant", 0, 2000, None))
    y = ("shared", (1998, 2006, "linear", 2, 2003, None))
    entries = [([a, b, c, d, e], [z]), ([y], [z]), ([z], [z])]
    result = _interval_coefficients(
        1, entries, start=2000, end=2002, retain_metadata=True
    )
    # Clip first segment to 2000..2001, second to 2001..2002.
    # Integral weights over two years: 1/2 constant, 1/4 linear,
    # 1/pi sine, 1/pi cosine; inactive factor zero.
    expected_weights = [0.5, 0.25, 1 / math.pi, 1 / math.pi, 0]
    expected = 2 * 0.5 + 3 * 0.25 + 4 / math.pi + 5 / math.pi
    np.testing.assert_allclose(
        result.harmonics.cosine, [expected, -4, 0], rtol=3e-15, atol=0
    )
    np.testing.assert_array_equal(result.harmonics.sine, [0, 0, 0])
    np.testing.assert_allclose(
        [w for _, w in result.responses[0][0]], expected_weights, rtol=3e-15, atol=0
    )
    assert result.interval == (2000, 2002)
    terms = result.terms[0][0]
    assert [t.identity for t in terms] == [
        "shared",
        "shared",
        "sine",
        "cos",
        "inactive",
    ]
    assert [t.origin for t in terms] == [1998, 2000, 2001, 2002, 2005]
    assert [t.active_window for t in terms] == [(2000, 2001)] * 2 + [
        (2001, 2002)
    ] * 2 + [None]
    assert terms[-1].window == (2005, 2006)
    assert terms[-1].weight == 0
    assert terms[3].period == 4
    assert result.terms[1][0][0].identity == "shared"
    assert result.terms[1][0][0].weight == -2
    legacy, weights = _interval_coefficients(1, entries, start=2000, end=2002)
    np.testing.assert_array_equal(legacy.cosine, result.harmonics.cosine)
    assert weights == result.responses


def test_short_interval_and_gap():
    start = 2000.0
    end = math.nextafter(start, math.inf)
    c = ("linear", (1999, 2001, "linear", 2, start, None))
    z = ("declared zero", (1999, 2001, "constant", 0, start, None))
    result = _interval_coefficients(
        0, [([c], [z])], start=start, end=end, retain_metadata=True
    )
    assert result.harmonics.cosine[0] == end - start
    assert result.terms[0][0][0].weight == (end - start) / 2
    assert result.terms[0][0][0].active_window == (start, end)
    with pytest.raises(ValueError, match="coverage"):
        _interval_coefficients(
            0, [([c], [z])], start=start, end=2002, retain_metadata=True
        )
    with pytest.raises(ValueError):
        _interval_coefficients(
            0, [([c], [])], start=start, end=end, retain_metadata=True
        )
