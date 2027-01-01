from math import pi

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics, synthesis

from pygeoid.reductions._compensation_layers import (
    _compensation_layers,
    _exterior_shell_potentials,
)

G = 6.67430e-11 * u.m**3 / (u.kg * u.s**2)
MASS = u.kg / u.m**2


def test_constant_shell_mass_balance():
    rho = 3 * u.kg / u.m**3
    h = 1 * u.m
    outer = 10 * u.m
    compensated = _compensation_layers(
        outer,
        h,
        rho,
        [
            ("shallow", 8 * u.m, -2 * u.kg / u.m**3, 0.25),
            ("deep", 5 * u.m, -4 * u.kg / u.m**3, 0.75),
        ],
    )
    layers = []
    for identity, radius, height, density in (("top", outer, h, rho), *compensated):
        layers.append(
            (
                identity,
                radius,
                Harmonics([height.magnitude * density.magnitude], [0]),
                height.units * density.units,
            )
        )
    result = _exterior_shell_potentials(layers, evaluation_radius=12 * u.m, G=G)
    assert [row[0] for row in result] == ["top", "shallow", "deep"]
    assert [row[1].m_as(u.m) for row in result] == [10, 8, 5]
    assert all(row[2] == 12 * u.m for row in result)
    expected = 4 * pi * G.magnitude * 10**2 * 3 / 12
    actual = [row[-1].cosine[0] for row in result]
    np.testing.assert_allclose(
        actual, [expected, -0.25 * expected, -0.75 * expected], atol=5e-23, rtol=0
    )
    assert abs(sum(actual)) <= 1e-22


def test_tesseral_and_depth_attenuation_with_other_units():
    # Degree-2, order-2 C and S in units g/cm³ times km. The product is
    # 1e6 kg/m². Use identical surface density patterns at two radii.
    unit = u.g / u.cm**3 * u.km
    mass = Harmonics([0, 0, 0, 0, 0, 4e-6], [0, 0, 0, 0, 0, -2e-6])
    layers = [("upper", 0.01 * u.km, mass, unit), ("lower", 0.005 * u.km, mass, unit)]
    result = _exterior_shell_potentials(layers, evaluation_radius=0.012 * u.km, G=G)
    for row, a in zip(result, (10, 5), strict=True):
        assert row[3] == unit and row[2].units == u.km
        # Direct normalised degree-2 kernel coefficients with SI mass
        # magnitudes +4 and -2 kg/m², respectively.
        factor = 4 * pi * G.magnitude * a**4 / (5 * 12**3)
        np.testing.assert_allclose(
            row[-1].cosine, [0, 0, 0, 0, 0, 4 * factor], rtol=3e-15, atol=0
        )
        np.testing.assert_allclose(
            row[-1].sine, [0, 0, 0, 0, 0, -2 * factor], rtol=3e-15, atol=0
        )
    ratio = result[1][-1].cosine[-1] / result[0][-1].cosine[-1]
    assert ratio == pytest.approx(1 / 16, rel=2e-15)
    # Independent point value P22 at equator, latitude 0 and longitude 30°.
    angle = np.pi / 6
    predicted = synthesis(result[0][-1], np.array([0.0]), np.array([angle]))[0]
    factor = 4 * pi * G.magnitude * 10**4 / (5 * 12**3)
    expected = (
        np.sqrt(15) / 2 * (4 * np.cos(2 * angle) - 2 * np.sin(2 * angle)) * factor
    )
    assert predicted == pytest.approx(expected, rel=5e-15, abs=1e-23)


def test_boundary_shell_surface_and_invalid_inputs():
    layer = ("a", 10 * u.m, Harmonics([1], [0]), MASS)
    row = _exterior_shell_potentials([layer], evaluation_radius=10 * u.m, G=G)[0]
    assert row[-1].cosine[0] == pytest.approx(4 * pi * G.magnitude * 10)
    for layers, r, g in [
        ([layer], 9 * u.m, G),
        ([layer], 10 * u.m, -G),
        ([layer, layer], 10 * u.m, G),
        ([layer, ("b", 5 * u.m, Harmonics([0, 0, 0], [0, 0, 0]), MASS)], 10 * u.m, G),
        ([("b", 5 * u.m, Harmonics([0], [0]), u.m)], 10 * u.m, G),
        ([], 10 * u.m, G),
    ]:
        with pytest.raises((ValueError, TypeError)):
            _exterior_shell_potentials(layers, evaluation_radius=r, G=g)


def test_tiny_exterior_factor_retains_scaled_mass():
    # The degree-two factor alone is 2**-1080. With a large finite
    # coefficient the final potential is still a normal binary64 value.
    h = Harmonics([0, 0, 0, 2.0**900, 0, 0], [0] * 6)
    row = _exterior_shell_potentials(
        [("mass", 1 * u.m, h, MASS)], evaluation_radius=2.0**540 * u.m, G=G
    )[0]
    assert row[-1].cosine[3] == pytest.approx(
        4 * pi * G.magnitude / 5 * 2.0**-720, rel=5e-15, abs=0
    )
