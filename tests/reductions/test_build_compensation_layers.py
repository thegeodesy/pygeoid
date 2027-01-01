import pytest
from thegeodesy import u

from pygeoid.reductions._compensation_layers import _compensation_layers


def test_mass():
    unit = u.kg / u.m**3
    layers = [("a", 8 * u.m, -2 * unit, 0.25), ("b", 5 * u.m, -4 * unit, 0.75)]
    out = _compensation_layers(10 * u.m, 1 * u.m, 3 * unit, layers)
    assert sum(
        (r.magnitude**2 * h.magnitude * rho.magnitude for _, r, h, rho in out)
    ) == pytest.approx(-300)
    with pytest.raises(ValueError):
        _compensation_layers(10 * u.m, 1 * u.m, 3 * unit, layers[::-1])


def test_fraction_and_scale():
    unit = u.kg / u.m**3
    args = (2 * u.m, 1e-200 * u.m, 1 * unit)
    for invalid in (True, 1 * u.m):
        with pytest.raises((TypeError, ValueError)):
            _compensation_layers(*args, [("layer", 1 * u.m, 1 * unit, invalid)])
    result = _compensation_layers(*args, [("layer", 1e-160 * u.m, 1 * unit, 0.5)])
    assert result[0][2].m_as(u.m) == pytest.approx(-2e120)
