from datetime import datetime, timedelta

import numpy as np
from thegeodesy import u

from pygeoid.estimation._monthly_trends import _monthly_trends


def test_gaps():
    epochs = tuple(datetime(2020, m, 15) for m in (1, 3, 5, 7, 9, 11))
    origin = epochs[0]
    t = np.array([(d - origin).days / 365.25 for d in epochs])
    y = 1 + 2 * t + 3 * np.sin(2 * np.pi * t)
    rows = [
        ("A", y * u.m, np.ones(6), np.ones(6, bool)),
        ("B", y * u.m, np.ones(6), np.array([True, False] * 3)),
    ]
    result = list(
        _monthly_trends(
            rows,
            months=[(d.year, d.month) for d in epochs],
            epochs=epochs,
            windows=[(d - timedelta(days=1), d + timedelta(days=1)) for d in epochs],
            reference=origin,
            max_sites=2,
        )
    )
    fit = result[0][1][-1][0]
    np.testing.assert_allclose(fit.parameters, [1, 2, 3, 0], atol=1e-13, rtol=0)
    assert result[1][1] is None


def test_validate_before_excluding_site():
    import pytest

    t = datetime(2002, 1, 1)
    obs = ("X", [1] * 4 * u.m, [1] * 4, [True] * 4)
    kw = dict(
        months=[(2002, i) for i in range(1, 5)],
        epochs=[t] * 4,
        windows=[(t, t + timedelta(days=1))] * 4,
        reference=t,
        max_sites=1,
    )
    assert list(_monthly_trends([obs], **kw))[0][-1] == "rank deficient"
    with pytest.raises(ValueError):
        list(_monthly_trends([(*obs[:-1], [False] * 4)], **(kw | dict(epochs=[t] * 3))))
