from fractions import Fraction
from math import pi

import pytest
from thegeodesy import u

from pygeoid.reductions._column_balance import _ColumnBalance, _ColumnInterval

D = u.kg / u.m**3


def make(radius, intervals, omega=1.0):
    layers = [
        _ColumnInterval(label, lo * u.m, hi * u.m, rho * D)
        for label, (lo, hi, rho) in zip(("top", "root"), intervals, strict=True)
    ]
    return _ColumnBalance(radius * u.m, omega, *layers, "B", "F", "static")


@pytest.mark.parametrize(
    "intervals",
    [
        ((0, 1, 2), (-2, 0, -1)),
        ((-1, 0, -2), (-2, -1, 2)),
        ((0, 0, 8), (-2, 0, 0)),
    ],
)
def test_signed_intervals_against_exact_integer_cube_integrals(intervals):
    r = 10
    result = make(r, intervals, pi / 3)
    spherical = [
        Fraction(rho * ((r + hi) ** 3 - (r + lo) ** 3), 3) * pi / 3
        for lo, hi, rho in intervals
    ]
    planar = [rho * (hi - lo) * r**2 * pi / 3 for lo, hi, rho in intervals]
    assert [x.m_as(u.kg) for x in result.spherical_masses] == pytest.approx(
        spherical, rel=2e-15, abs=1e-12
    )
    assert [x.m_as(u.kg) for x in result.planar_masses] == pytest.approx(
        planar, rel=2e-15, abs=1e-12
    )
    assert result.spherical_residual.m_as(u.kg) == pytest.approx(
        sum(spherical), rel=2e-15, abs=1e-12
    )
    assert result.planar_residual.m_as(u.kg) == pytest.approx(
        sum(planar), rel=2e-15, abs=1e-12
    )


def test_large_radius_control_and_near_planar_limit():
    r = 10**12
    intervals = ((0, 2, 3), (-3, 0, -2))
    col = make(r, intervals)
    masses = [
        float(Fraction(rho * ((r + hi) ** 3 - (r + lo) ** 3), 3))
        for lo, hi, rho in intervals
    ]
    assert [x.m_as(u.kg) for x in col.spherical_masses] == pytest.approx(
        masses, rel=3e-15
    )
    assert col.planar_residual.m_as(u.kg) == 0
    # Exact signed residual, highly conditioned subtraction: allow eight
    # binary64 ulps of the individual masses, not a relative residual test.
    exact = 30 * r - 10
    assert col.spherical_residual.m_as(u.kg) == pytest.approx(
        exact, abs=8 * 2**30, rel=0
    )


def test_units_and_zero_radius_boundary():
    top = _ColumnInterval("top", -1 * u.km, 0 * u.km, 1 * u.g / u.cm**3)
    root = _ColumnInterval("root", -2 * u.km, -1 * u.km, -1 * u.g / u.cm**3)
    col = _ColumnBalance(2 * u.km, 1.0, top, root, "B", "F", "static")
    assert col.spherical_residual.m_as(u.kg) == pytest.approx(2e12, rel=2e-15)


@pytest.mark.parametrize(
    "r,intervals,omega",
    [
        (10, ((1, 0, 2), (-2, 0, -1)), 1),
        (10, ((0, 1, 2), (-2, 0.1, -1)), 1),
        (10, ((0, 1, 2), (-11, -1, -1)), 1),
        (0, ((0, 1, 2), (-2, 0, -1)), 1),
        (10, ((0, 1, 2), (-2, 0, -1)), 0),
        (10, ((0, 1, 2), (-2, 0, -1)), 4 * pi + 0.1),
    ],
)
def test_invalid_declarations(r, intervals, omega):
    with pytest.raises(ValueError):
        make(r, intervals, omega)
