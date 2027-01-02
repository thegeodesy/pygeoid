"""Analytic homogeneous sphere-volume comparison for ideal thin shells."""

from fractions import Fraction
from math import pi

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._shell_reference import _shell_reference

G = 2e-8 * u.m**3 / (u.kg * u.s**2)
DENSITY = u.kg / u.m**3
POTENTIAL = u.m**2 / u.s**2
ACCELERATION = u.m / u.s**2
A, B, R = 1000, 1500, 3000


def _evaluate(boundaries, coefficient, unit, thickness):
    shape = Ellipsoid("shape", "Synthetic", 800 * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    position = Position([R, 0, 0] * u.m, shape, "F", epoch)
    sites = FieldSites({"fixed": Site("fixed", position)})
    model = GravityModel(
        name="Background",
        body="Synthetic",
        frame="F",
        tide_system=None,
        gm=4 * u.m**3 / u.s**2,
        radius=900 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    return _shell_reference(
        model,
        sites,
        Harmonics([coefficient], [0]),
        boundaries,
        density_unit=unit,
        density_body="Synthetic",
        density_frame="F",
        density_source="Synthetic homogeneous density",
        normalisation="4pi",
        complete=True,
        tide_system=None,
        thickness=thickness,
        G=G,
        mask=[False],
        block_size=1,
    )


@pytest.mark.parametrize(
    "thickness,physical_h",
    [
        (2000 * u.mm, Fraction(2)),
        (1 * u.mm, Fraction(1, 1000)),
    ],
)
def test_thin_shell_mass_against_two_sphere_volume_difference(thickness, physical_h):
    # The implemented interface models ideal thin shells, not finite
    # inner/outer boundary integration. For a finite homogeneous layer
    # centred on radius a, compare M = rho*(V(a+h/2)-V(a-h/2)).
    # The omitted cubic term is common to both reference radii.
    rho = 2500

    def finite_mass(radius):
        lo, hi = radius - physical_h / 2, radius + physical_h / 2
        return float(Fraction(4, 3) * rho * (hi**3 - lo**3)) * pi

    expected = [finite_mass(a) for a in (A, B)]
    cubic_correction = float(rho * physical_h**3 / 3) * pi
    boundaries = (("small", 1 * u.km), ("large", 1500 * u.m))
    result = _evaluate(boundaries, 2.5, u.g / u.cm**3, thickness)
    equivalent = _evaluate(boundaries, rho, DENSITY, float(physical_h) * u.m)
    assert result.density_mean.m_as(DENSITY) == pytest.approx(rho, rel=2e-15)
    assert result.thickness.m_as(u.m) == pytest.approx(float(physical_h), rel=2e-15)
    for case, other, volume_mass in zip(
        result.shells, equivalent.shells, expected, strict=True
    ):
        predicted = volume_mass - cubic_correction
        assert case.mass.m_as(u.kg) == pytest.approx(predicted, rel=4e-15, abs=0)
        assert other.mass.m_as(u.kg) == pytest.approx(predicted, rel=4e-15, abs=0)
        # Newton's spherical shell theorem at explicitly exterior radius.
        np.testing.assert_allclose(
            case.potential.m_as(POTENTIAL),
            [G.magnitude * predicted / R],
            rtol=5e-15,
            atol=0,
        )
        np.testing.assert_allclose(
            case.inward.m_as(ACCELERATION),
            [G.magnitude * predicted / R**2],
            rtol=5e-15,
            atol=0,
        )
    # The equal cubic finite-thickness corrections cancel in the
    # comparison, so the difference of the two finite-shell masses
    # equals the ideal thin-shell mass difference exactly analytically.
    expected_difference = expected[1] - expected[0]
    assert result.mass_change.m_as(u.kg) == pytest.approx(
        expected_difference, rel=6e-15, abs=0
    )
    reverse = _evaluate(boundaries[::-1], 2.5, u.g / u.cm**3, thickness)
    assert reverse.mass_change == -result.mass_change
    np.testing.assert_allclose(
        reverse.potential_change.m_as(POTENTIAL),
        [-G.magnitude * expected_difference / R],
        rtol=6e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        reverse.inward_change.m_as(ACCELERATION),
        [-G.magnitude * expected_difference / R**2],
        rtol=6e-15,
        atol=0,
    )


def test_zero_and_negative_thickness_and_invalid_radius():
    boundaries = (("small", A * u.m), ("large", B * u.m))
    zero = _evaluate(boundaries, 2500, DENSITY, 0 * u.mm)
    assert zero.mass_change == 0 * u.kg
    assert all(case.mass == 0 * u.kg for case in zero.shells)
    with pytest.raises(ValueError, match="thickness"):
        _evaluate(boundaries, 2500, DENSITY, -1 * u.mm)
    with pytest.raises(ValueError):
        _evaluate((("small", -1 * u.m), ("large", B * u.m)), 2500, DENSITY, 1 * u.mm)
