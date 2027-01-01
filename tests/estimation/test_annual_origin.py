import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._annual_trend import _annual_trend


def test_rotation_gain_and_phase():
    days = np.array([0, 30, 91, 130, 210, 300, 400, 510, 620.0])
    t = days / 365.25
    y = 2 + 3 * t - 4 * np.sin(2 * np.pi * t) - 1e-4 * np.cos(2 * np.pi * t)
    kw = dict(
        origin=0 * u.day,
        weights=np.arange(1, 10) * 1e8,
        valid=[True, False, *[True] * 7],
    )
    a, _, mask, phase = _annual_trend(days * u.day, y * u.m, **kw)
    assert phase.magnitude < 0 and phase.magnitude == pytest.approx(
        np.arctan2(-1e-4, -4), abs=1e-12
    )
    shift = 0.125
    b, *_ = _annual_trend(
        days * u.day, y * u.m, **(kw | {"origin": shift * 365.25 * u.day})
    )
    c, s = np.cos(2 * np.pi * shift), np.sin(2 * np.pi * shift)
    np.testing.assert_allclose(
        b.parameters,
        [2 + 3 * shift, 3, -4 * c + 1e-4 * s, -4 * s - 1e-4 * c],
        rtol=0,
        atol=2e-12,
    )
    pert = y.copy()
    pert[2] += 0.001
    after, *_ = _annual_trend(days * u.day, pert * u.m, **kw)
    np.testing.assert_allclose(
        after.parameters - a.parameters, 0.001 * a.gain[:, 1], rtol=0, atol=1e-12
    )
    assert _annual_trend(days * u.day, (2 + 3 * t) * u.m, **kw)[-1] is None
    assert mask.sum() == 8
