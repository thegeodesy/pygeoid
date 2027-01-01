import math

import numpy as np
import pytest
from scipy.integrate import quad

from pygeoid.models._mean_factors import _mean_factor


@pytest.mark.parametrize("kind,func", [("sine", math.sin), ("cosine", math.cos)])
def test_means(kind, func):
    for a, b in [(-0.3, 0.2), (3.2, 3.5), (0.25, 0.25 + 1e-10), (0, 1)]:
        expected = quad(
            lambda q: func(2 * math.pi * (a + (b - a) * q)), 0, 1, epsabs=1e-13
        )[0]
        assert _mean_factor(kind, a, b, period=1) == pytest.approx(expected, abs=2e-14)
    assert _mean_factor(kind, 0, 1, period=1) == 0


def test_invalid_and_trend():
    assert _mean_factor("linear", -2, -1) == -1.5
    with pytest.raises(ValueError):
        _mean_factor("linear", np.ma.array([1], mask=True), [2])
    with pytest.raises(ValueError):
        _mean_factor("cosine", 0, 1, period=1e-20)


def test_narrow_mean_keeps_fractional_cycle():
    step = np.nextafter(0.0, 1.0)
    # Half a cycle has a finite mean even when half its duration rounds to zero.
    assert _mean_factor("sine", 0, step, period=2 * step) == pytest.approx(
        2 / math.pi, abs=3e-16
    )
    assert _mean_factor("cosine", 0, step, period=2 * step) == pytest.approx(
        0, abs=1e-16
    )
    assert _mean_factor("linear", step, 2 * step) == 2 * step
