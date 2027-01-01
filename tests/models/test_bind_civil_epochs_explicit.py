import math
from datetime import UTC, date, datetime, timedelta
from fractions import Fraction

import numpy as np
import pytest

from pygeoid.models._temporal_factors import _civil_elapsed, _civil_temporal_factor


def test_civil_epochs():
    convention = "gregorian-julian-year"
    start = datetime(2020, 2, 28, 23, 59)
    t = datetime(2020, 2, 29)
    end = datetime(2020, 2, 29, 0, 1)
    origin = datetime(2020, 3, 1)
    # Civil leap day traverses one 86400-second day, not zero or 2 days.
    assert _civil_elapsed(t, origin, convention=convention) == Fraction(-4, 1461)
    kw = dict(start=start, end=end, convention=convention)
    assert _civil_temporal_factor("linear", t, origin, **kw) == float(
        Fraction(-4, 1461)
    )
    expected = math.sin(-2 * math.pi * 4 / 1461)
    np.testing.assert_allclose(
        _civil_temporal_factor("sine", t, origin, period=1, **kw), expected, atol=2e-16
    )
    first = _civil_temporal_factor("linear", start, t, **kw)
    assert first == -60 / 31557600
    assert _civil_temporal_factor("linear", t, t, **kw) == 0
    last = end - timedelta(microseconds=1)
    assert _civil_temporal_factor("linear", last, t, **kw) > 0
    with pytest.raises(ValueError):
        _civil_temporal_factor("linear", end, t, **kw)
    # Large epoch translation preserves the elapsed interval.
    shift = timedelta(days=365 * 700)
    assert _civil_temporal_factor(
        "linear",
        t + shift,
        origin + shift,
        start=start + shift,
        end=end + shift,
        convention=convention,
    ) == float(Fraction(-4, 1461))
    for bad in (
        date(2020, 2, 29),
        t.replace(fold=1),
        t.replace(tzinfo=UTC),
        np.datetime64(t),
    ):
        with pytest.raises(ValueError):
            _civil_temporal_factor("linear", t, bad, **kw)
    with pytest.raises(ValueError):
        _civil_elapsed(t, origin, convention="decimal-calendar-year")
