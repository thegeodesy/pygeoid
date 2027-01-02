from math import pi

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics, synthesis

from pygeoid.reductions._compensation_budget import (
    _BudgetLayer,
    _compensation_budget,
)

G = 6.67430e-11 * u.m**3 / (u.kg * u.s**2)
DENSITY = u.kg / u.m**3
MASS_TOL = 1e-10 * u.kg
ATTR_TOL = 5e-23


def layer(identity, r, rho, c, s, *, unit=u.m, known=True):
    return _BudgetLayer(identity, r * u.m, rho * DENSITY, Harmonics(c, s), unit, known)


def budget(top, comp, **kwargs):
    options = dict(
        evaluation_radius=12 * u.m,
        G=G,
        body="Earth",
        frame="body-fixed",
        epoch="static",
        complete_support=True,
        mass_tolerance=MASS_TOL,
    )
    options.update(kwargs)
    return _compensation_budget(top, comp, **options)


def test_balanced_mass_does_not_imply_attraction_cancellation():
    # C00 + mean and C11/S11; 100*3 and 25*(-12) balance in kg/radian².
    # Negative density contrast and positive thickness describe negative mass.
    top = layer("top", 10, 3, [1, 0, 2], [0, 0, -1])
    comp = layer("root", 5, -12, [0.001, 0, 0.002], [0, 0, -0.001], unit=u.km)
    mass = 4 * pi * 300
    a0 = G.magnitude * mass / 12**2
    # n=1 coefficient independent from direct thin-shell degree transfer:
    c = 4 * pi * G.magnitude * 2 / (3 * 12**3) * (10**3 * 6 - 5**3 * 24)
    s = -c / 2
    result = budget([top], [comp])
    assert result.balanced is True and result.complete_support is True
    assert result.topography[0].mass.m_as(u.kg) == pytest.approx(mass, abs=1e-10, rel=0)
    assert result.compensation[0].mass.m_as(u.kg) == pytest.approx(
        -mass, abs=1e-10, rel=0
    )
    assert abs(result.supplied_mass_residual.m_as(u.kg)) <= MASS_TOL.magnitude
    assert result.topography[0].attraction.cosine[0] == pytest.approx(
        a0, abs=ATTR_TOL, rel=5e-15
    )
    np.testing.assert_allclose(
        result.total_attraction.cosine, [0, 0, c], atol=ATTR_TOL, rtol=5e-15
    )
    np.testing.assert_allclose(
        result.total_attraction.sine, [0, 0, s], atol=ATTR_TOL, rtol=5e-15
    )
    # Fully normalized, phase-free P11 = sqrt(3) at the equator.
    expected = np.sqrt(3) * s
    actual = synthesis(result.total_attraction, np.array([0.0]), np.array([pi / 2]))[0]
    assert actual == pytest.approx(expected, abs=ATTR_TOL, rel=5e-15)


def test_residual_and_incomplete_support():
    top = layer("top", 10, 3, [1], [0])
    comp = layer("root", 5, -12, [0.5], [0])
    expected = 4 * pi * 150
    result = budget([top], [comp])
    assert result.balanced is False
    assert result.supplied_mass_residual.m_as(u.kg) == pytest.approx(
        expected, abs=1e-10, rel=0
    )
    assert result.total_attraction.cosine[0] == pytest.approx(
        G.magnitude * expected / 12**2, abs=ATTR_TOL, rel=5e-15
    )
    partial = budget([top], [comp], complete_support=False)
    assert partial.balanced is None and partial.total_attraction is None
    assert partial.supplied_mass_residual == result.supplied_mass_residual
    unknown = budget([top], [layer("root", 5, -12, [0], [0], known=False)])
    assert unknown.supplied_mass_residual is None and unknown.balanced is None
    assert unknown.compensation[0].mass is None
    different_band = budget([top], [layer("root", 5, -12, [1, 0, 0], [0] * 3)])
    assert different_band.complete_support is False and different_band.balanced is None
    assert abs(different_band.supplied_mass_residual.m_as(u.kg)) <= MASS_TOL.magnitude


def test_surface_boundary_and_explicit_tolerance():
    top = layer("top", 10, 3, [-1], [0])
    comp = layer("root", 5, 12, [1], [0])
    result = budget([top], [comp], evaluation_radius=10 * u.m, mass_tolerance=0 * u.kg)
    assert result.balanced is True
    assert result.topography[0].attraction.cosine[0] == pytest.approx(
        -4 * pi * G.magnitude * 3, abs=ATTR_TOL, rel=5e-15
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"evaluation_radius": 9 * u.m},
        {"G": -G},
        {"mass_tolerance": -1 * u.kg},
        {"mass_tolerance": 1 * u.m},
        {"complete_support": 1},
        {"epoch": ""},
    ],
)
def test_invalid_budget_declarations(kwargs):
    with pytest.raises((TypeError, ValueError)):
        budget(
            [layer("top", 10, 3, [1], [0])], [layer("root", 5, -12, [1], [0])], **kwargs
        )


@pytest.mark.parametrize(
    "comp",
    [
        layer("top", 5, -12, [1], [0]),
        layer("root", 10, -12, [1], [0]),
        layer("root", 0, -12, [1], [0]),
        layer("root", 5, 0, [1], [0]),
        layer("root", 5, -12, [1], [0], known=False),
        layer("root", 5, -12, [1], [0], unit=u.s),
    ],
)
def test_invalid_layer(comp):
    with pytest.raises((TypeError, ValueError)):
        budget([layer("top", 10, 3, [1], [0])], [comp])
