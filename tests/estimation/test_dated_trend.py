from datetime import datetime, timedelta

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._annual_trend import _dated_trend


def test_fit():
    ref = datetime(2024, 1, 1)
    epochs = [datetime(2024, m, 15, 12) for m in (1, 3, 4, 6, 8, 10, 12)]
    months = [(t.year, t.month) for t in epochs]
    windows = [(t - timedelta(days=5), t + timedelta(days=5)) for t in epochs]
    x = np.array([(t - ref).total_seconds() / 86400 / 365.25 for t in epochs])
    y = 3 + 2 * x + 4 * np.sin(2 * np.pi * x) - np.cos(2 * np.pi * x)
    kw = dict(
        reference=ref, weights=[1] * len(x), valid=[True] * len(x), windows=windows
    )
    out = _dated_trend(months, epochs, y * u.m, **kw)
    np.testing.assert_allclose(out[-1][0].parameters, [3, 2, 4, -1], rtol=2e-14)
    with pytest.raises(ValueError):
        _dated_trend([months[0]] * len(x), epochs, y * u.m, **kw)
    with pytest.raises(ValueError):
        _dated_trend(months, [epochs[0].replace(fold=1), *epochs[1:]], y * u.m, **kw)
    # A declared monthly solution can have an effective epoch in the next month.
    labelled = [(2023, 12), *months[1:]]
    assert _dated_trend(labelled, epochs, y * u.m, **kw)[0] == tuple(labelled)
    for invalid in [(2024, 13), (2024, True), [2024, 1]]:
        with pytest.raises(ValueError, match="month labels"):
            _dated_trend([invalid, *months[1:]], epochs, y * u.m, **kw)
