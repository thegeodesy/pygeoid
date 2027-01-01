import pytest
from thegeodesy import u

from pygeoid.reductions._layer_anomaly import _layer_anomaly


def test_weights():
    r = 10 * u.m
    p = u.m**2 / u.s**2
    n = (0, 1, 2)
    a = ("global", "Earth", r, n, [1, 2, 3] * p)
    b = ("terrain", "Earth", r, n, [1, -2, 3] * p)
    ids, (g, t, d) = _layer_anomaly(a, [b], degrees=n, radius=r, body="Earth")
    assert ids == ("terrain",)
    assert g.magnitude == pytest.approx(0.2)
    assert t.magnitude == pytest.approx(0.6)
    assert d.magnitude == pytest.approx(-0.4)
    with pytest.raises(ValueError):
        _layer_anomaly(a, [a], degrees=n, radius=r, body="Earth")


def test_layer_arrays_and_cancellation():
    import numpy as np

    r = [1, 2] * u.m
    n = [0, 1, 2]
    unit = u.m**2 / u.s**2
    g = ("g", "A", r, n, [[0, 0, 1], [0, 0, 2]] * unit)
    layer = ("a", "A", r, n, [[1e16, 0.5, -1e16 / 3], [1e16, 0.5, -1e16 / 3]] * unit)
    _, (_, t, _) = _layer_anomaly(g, [layer], degrees=n, radius=r, body="A")
    np.testing.assert_array_equal(t.magnitude, [1, 0.5])


def test_residual_preserves_low_order_term():
    r = 1 * u.m
    unit = u.m**2 / u.s**2
    n = [0, 1, 2]
    g = ("g", "A", r, n, [-1e18, 0, 0.25] * unit)
    layer = ("a", "A", r, n, [1e18, 0, 0] * unit)
    _, (_, _, residual) = _layer_anomaly(g, [layer], degrees=n, radius=r, body="A")
    assert residual.magnitude == 0.25
