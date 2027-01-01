import pytest
from thegeodesy import u

from pygeoid.reductions._complete_anomaly import _isostatic_response


def test_layers():
    p = u.m**2 / u.s**2
    r = 4 * u.m
    a = ("top", "Earth", r, [1, 2, 3] * p)
    b = ("comp", "Earth", r, [-1, -2, -3] * p)
    kw = dict(degrees=[0, 1, 2], radius=r, body="Earth")
    ids, g = _isostatic_response([1, 2, 3] * p, [a, b], **kw)
    assert ids == ("top", "comp") and g[1].magnitude == 0
    assert g[0].magnitude == 0.5 and g[2].magnitude == 0.5
    _, g = _isostatic_response(
        [0, 2, 0] * p, [("degree1", "Earth", r, [0, 2, 0] * p)], **kw
    )
    assert g[0].magnitude == 0 and g[1].magnitude == 1
    with pytest.raises(ValueError):
        _isostatic_response([1, 2, 3] * p, [a, a], **kw)

    for invalid in ("", float("nan")):
        with pytest.raises(ValueError, match="identity"):
            _isostatic_response([1, 2, 3] * p, [(invalid, *a[1:])], **kw)


def test_compensated_residual():
    p = u.m**2 / u.s**2
    r = 4 * u.m
    layers = [
        (str(i), "Earth", r, [value] * p) for i, value in enumerate((1, 1e30, -1e30))
    ]
    _, (_, attraction, anomaly) = _isostatic_response(
        [0] * p, layers, degrees=[2], radius=r, body="Earth"
    )
    assert attraction.m_as(u.m / u.s**2) == 0.75
    assert anomaly == -attraction
