import numpy as np
import pytest
from thegeodesy import u

from pygeoid.reductions._layer_anomaly import _paired_layer_anomaly


def test_distinct_reference_surfaces():
    n = [0, 1, 2]
    p = u.m**2 / u.s**2
    a = ("global", "Earth", 2 * u.km, n, [[8, 16, 32], [8, 16, 32]] * p)
    # Topographic reference different from global, and per-site.
    b = (
        "terrain",
        "Earth",
        [1000, 2000] * u.m,
        n,
        [[0, 160000, 320000], [0, 160000, 320000]] * u.cm**2 / u.s**2,
    )
    r = [4, 8] * u.km
    ids, (g, t, d) = _paired_layer_anomaly(a, [b], degrees=n, radius=r, body="Earth")
    assert ids == ("terrain",)
    unit = u.m / u.s**2
    # Manual degree contributions: global first row [-4,0,4], second [-2,0,0.5].
    # Terrain ratio 1/4 both sites: degree 1 -> 1, degree 2 -> 0.5.
    g_expected = [0, -1.5 / 8000]
    t_expected = [3.5 / 4000, 3.5 / 8000]
    np.testing.assert_allclose(g.m_as(unit), g_expected, rtol=0, atol=1e-18)
    np.testing.assert_allclose(t.m_as(unit), t_expected, rtol=0, atol=1e-18)
    np.testing.assert_allclose(
        d.m_as(unit), np.array(g_expected) - t_expected, rtol=0, atol=1e-18
    )
    # Inward evaluation of either source is refused.
    for bad in ([1, 8] * u.km, [4, 1] * u.km):
        with pytest.raises(ValueError):
            _paired_layer_anomaly(a, [b], degrees=n, radius=bad, body="Earth")
    with pytest.raises(ValueError):
        _paired_layer_anomaly(a, [b], degrees=n[::-1], radius=r, body="Earth")


def test_cancellation_and_boundary():
    n = [0, 1, 2]
    p = u.m**2 / u.s**2
    # At radius 2 m: global degree 2 -> 6; terrain degree 1 -> 3.
    a = ("g", "Earth", 1 * u.m, n, [0, 32, 48] * p)
    b = ("t", "Earth", 2 * u.m, n, [0, 3, 0] * p)
    _, (g, t, d) = _paired_layer_anomaly(
        a, [b], degrees=n, radius=2 * u.m, body="Earth"
    )
    assert (g.magnitude, t.magnitude, d.magnitude) == (3, 3, 0)


def test_extreme_continuation_before_scaling():
    # 2**-1075 rounds to zero, but multiplying by 2**600 first
    # gives a representable degree potential and anomaly.
    v = [2.0**600] * u.m**2 / u.s**2
    g = ("field", "body", 1 * u.m, [1074], v)
    _, (result, _, _) = _paired_layer_anomaly(
        g, [], degrees=[1074], radius=2 * u.m, body="body"
    )
    assert result.m_as(u.m / u.s**2) == 1073 * 2.0**-476
    with pytest.raises(ValueError):
        _paired_layer_anomaly(
            (np.nan, *g[1:]), [], degrees=[1074], radius=1 * u.m, body="body"
        )
