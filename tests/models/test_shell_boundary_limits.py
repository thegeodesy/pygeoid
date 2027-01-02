"""Exterior thin-shell limit at unequal shell boundaries and adjacent radii."""

from math import pi, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._shell_reference import _shell_reference

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
RHO = u.kg / u.m**3
G = 1 * u.m**3 / (u.kg * u.s**2)
BOUNDARY = 8.0
INSIDE = np.nextafter(BOUNDARY, 0.0)
OUTSIDE = np.nextafter(BOUNDARY, np.inf)


def sites_and_model(points):
    shape = Ellipsoid("Shape", "Synthetic", 2 * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    sites = FieldSites(
        {
            key: Site(key, Position(np.asarray(xyz) * u.m, shape, "F", epoch))
            for key, xyz in points.items()
        }
    )
    model = GravityModel(
        name="Background",
        body="Synthetic",
        frame="F",
        tide_system=None,
        gm=16 * u.m**3 / u.s**2,
        radius=3 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    return sites, model


def evaluate(sites, model, density, mask):
    return _shell_reference(
        model,
        sites,
        density,
        (("inner", 4 * u.m), ("outer", BOUNDARY * u.m)),
        density_unit=RHO,
        density_body="Synthetic",
        density_frame="F",
        density_source="hand angular density",
        normalisation="4pi",
        complete=True,
        tide_system=None,
        thickness=0.5 * u.m,
        G=G,
        mask=mask,
        block_size=2,
    )


@pytest.mark.parametrize("c00,c20", [(2.5, 0), (0, 0.25), (2.5, 0.25)])
def test_exterior_boundary_and_next_float_degree_zero_and_two(c00, c20):
    # Cartesian axis coordinates have an exact declared radial distance.
    # The outer shell boundary is shared by the first and third site; the
    # next representable radius is sampled at the same angular directions.
    sites, model = sites_and_model(
        {
            "equator-boundary": (BOUNDARY, 0, 0),
            "equator-outside": (OUTSIDE, 0, 0),
            "pole-boundary": (0, 0, BOUNDARY),
            "pole-outside": (0, 0, OUTSIDE),
        }
    )
    r = np.array([BOUNDARY, OUTSIDE, BOUNDARY, OUTSIDE])
    np.testing.assert_array_equal(sites.radii.nominal.m_as(u.m), r)
    density = Harmonics([c00, 0, 0, c20, 0, 0], [0] * 6)
    result = evaluate(sites, model, density, [False] * 4)
    assert result.ids == sites.ids
    assert result.shells[1].radius == BOUNDARY * u.m
    assert result.model_radius == 3 * u.m and result.shape_radius == 2 * u.m
    # P20 fully normalised: sqrt(5)/2 * (3 sin(phi)^2 - 1).
    degree_two = c20 * np.array([-sqrt(5) / 2, -sqrt(5) / 2, sqrt(5), sqrt(5)])
    np.testing.assert_allclose(
        result.density.m_as(RHO), c00 + degree_two, atol=2e-14, rtol=0
    )
    v, g = [], []
    for a, case in zip((4.0, BOUNDARY), result.shells, strict=True):
        # Independent exterior shell formula, including equality:
        # V=4*pi*G*a²*h/r [rho00 + (a/r)² rho20 P20/5];
        # inward=-dV/dr, degree two multiplies by (n+1)=3.
        mass = 4 * pi * a * a * 0.5 * c00
        assert case.mass.m_as(u.kg) == pytest.approx(mass, abs=0, rel=5e-15)
        v.append(4 * pi * a * a * 0.5 / r * (c00 + (a / r) ** 2 * degree_two / 5))
        g.append(
            4 * pi * a * a * 0.5 / r**2 * (c00 + 3 * (a / r) ** 2 * degree_two / 5)
        )
        np.testing.assert_allclose(case.potential.m_as(POT), v[-1], rtol=2e-14, atol=0)
        np.testing.assert_allclose(case.inward.m_as(ACC), g[-1], rtol=2e-14, atol=0)
    np.testing.assert_allclose(
        result.potential_change.m_as(POT), v[1] - v[0], rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        result.inward_change.m_as(ACC), g[1] - g[0], rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        result.model_potential.m_as(POT), 16 / r, rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        result.model_inward.m_as(ACC), 16 / r**2, rtol=2e-14, atol=0
    )


def test_immediately_interior_is_refused_unless_explicitly_missing():
    sites, model = sites_and_model(
        {
            "boundary": (BOUNDARY, 0, 0),
            "inside": (INSIDE, 0, 0),
            "outside": (OUTSIDE, 0, 0),
        }
    )
    np.testing.assert_array_equal(
        sites.radii.nominal.m_as(u.m), [BOUNDARY, INSIDE, OUTSIDE]
    )
    density = Harmonics([1, 0, 0, 0.2, 0, 0], [0] * 6)
    with pytest.raises(ValueError, match="exterior evaluation"):
        evaluate(sites, model, density, [False] * 3)
    result = evaluate(sites, model, density, [False, True, False])
    np.testing.assert_array_equal(result.missing, [False, True, False])
    for values in (
        result.density,
        result.model_potential,
        result.model_inward,
        result.potential_change,
        result.inward_change,
        *(case.potential for case in result.shells),
        *(case.inward for case in result.shells),
    ):
        assert np.isfinite(values.magnitude[[0, 2]]).all()
        assert np.isnan(values.magnitude[1])
