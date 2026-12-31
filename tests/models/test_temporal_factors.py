import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._temporal_factors import _temporal_factor


def test_factors():
    t = [0, 0.25, 0.5, -0.25]
    np.testing.assert_array_equal(_temporal_factor("constant", t), np.ones(4))
    np.testing.assert_array_equal(_temporal_factor("linear", t), t)
    np.testing.assert_allclose(
        _temporal_factor("sine", t, period=1), [0, 1, 0, -1], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        _temporal_factor("cosine", t, period=1), [1, 0, -1, 0], rtol=0, atol=1e-15
    )
    assert _temporal_factor("sine", 0.125, period=0.5) == 1
    assert _temporal_factor("linear", np.nextafter(1.0, 0.0)) < _temporal_factor(
        "linear", 1.0
    )


@pytest.mark.parametrize("t,p", [(np.nan, 1), (1, 0), (1, -1), (1, np.inf)])
def test_invalid(t, p):
    with pytest.raises(ValueError):
        _temporal_factor("cosine", t, period=p)


def test_per_term_origins_and_periods():
    elapsed = 0.75 - np.array([0.5, 0.875, 0.75])
    periods = [1, 0.5, 2]
    np.testing.assert_allclose(
        _temporal_factor("sine", elapsed, period=periods),
        [1, -1, 0],
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        _temporal_factor("cosine", elapsed, period=periods),
        [0, 0, 1],
        rtol=0,
        atol=1e-15,
    )
    # A quarter-day must never be reinterpreted as a quarter-year.

    for t in [
        np.array([0.25]) * u.day,
        np.ma.masked_all(1),
        np.array([0.25 + 1j]),
        True,
    ]:
        with pytest.raises((TypeError, ValueError)):
            _temporal_factor("sine", t, period=1)
