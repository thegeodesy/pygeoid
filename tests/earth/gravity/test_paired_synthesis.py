"""Paired observations and gridded harmonic synthesis."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import GRS80, LevelEllipsoid, normal_gravity
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, evaluate_model
from pygeoid.reductions import harmonic_reduction

RADIUS = 6_371_000 * u.m


def model(*, zonal=False):
    # Fully normalised zonal terms give downward gravity 4 + 16 P2(sin lat)
    # in microgals on the reference sphere, without centrifugal acceleration.
    coefficients = np.zeros((2, 3, 3))
    coefficients[0, 0, 0] = 1
    coefficients[0, 2, 0] = 16 / (3 * np.sqrt(5) * 4)
    if not zonal:
        coefficients[:, 2, 2] = [0.03, -0.07]
    return GravityModel(
        name="paired",
        body="Earth",
        tide_system=None,
        coefficients=Harmonics.from_arrays(coefficients),
        gm=4 * u.uGal * RADIUS**2,
        radius=RADIUS,
    )


def test_equal_radius_preserves_order_and_repeated_sites():
    field = model(zonal=True)
    lat = np.array([0, 30, 60, 45])
    expected = np.array([-4, 2, 14, 8])

    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 3, 0]):
        result = evaluate_model(
            field, lat[order] * u.deg, -106 * u.deg, RADIUS
        ).harmonics
        gravity = -result.field.outward.m_as(u.uGal)

        # Allow round-off in the normalised Legendre functions and unit conversion.
        np.testing.assert_allclose(gravity, expected[order], rtol=0, atol=5e-14)


@pytest.mark.parametrize(
    ("lat", "lon", "height"),
    [
        (25, [5, 15, 5], [0, 1, 0]),
        ([25, 45, 60], [5, 15, 5], [0, 500, 0]),
        ([[25], [45]], [5, 15, 30], [[0], [20]]),
        ([[25, 25, 25], [45, 45, 45]], [[5, 15, 30], [70, 90, 10]], 0),
        ([[25, 45], [60, 70]], [[5, 15], [30, 10]], [[0, 1], [2, 3]]),
        ([[25], [45]], [[5], [15]], 0),
        ([25], [15], [10]),
    ],
)
def test_synthesis_matches_scalar_evaluations(lat, lon, height):
    field = model()
    lat, lon, radius = lat * u.deg, lon * u.deg, RADIUS + height * u.m
    coords = np.broadcast_arrays(lat.magnitude, lon.magnitude, radius.m_as(u.m))
    shape = coords[0].shape

    def values(phi, lam, r):
        result = evaluate_model(
            field, phi * u.deg, lam * u.deg, r * u.m, block_size=2
        ).harmonics
        return np.stack(
            [
                item.magnitude
                for item in (
                    *result.field,
                    result.latitude_derivative,
                    result.longitude_derivative,
                )
            ],
            axis=-1,
        )

    batch = values(*coords)
    expected = [values(*xyz) for xyz in zip(*(a.flat for a in coords), strict=True)]

    assert batch.shape == (*shape, 6)
    np.testing.assert_allclose(batch, np.reshape(expected, batch.shape), rtol=5e-15)


def test_radius_in_kilometres():
    field = model()
    sites = ([25, 45] * u.deg, [5, 15] * u.deg)
    km = evaluate_model(field, *sites, RADIUS.to(u.km)).harmonics
    metres = evaluate_model(field, *sites, RADIUS).harmonics
    np.testing.assert_allclose(
        km.field.potential.magnitude, metres.field.potential.magnitude, rtol=5e-15
    )


@pytest.mark.parametrize("lat", [[25], [[25], [45]]])
def test_height_anomaly_preserves_singleton_axes(lat):
    field = replace(model(), gm=GRS80.gm, radius=GRS80.a)
    sites = (lat * u.deg, 5 * u.deg, GRS80.a)
    height = harmonic_reduction(field, *sites, reference=GRS80).height_anomaly
    explicit = harmonic_reduction(
        field, *sites, reference=GRS80, reference_potential=GRS80.surface_potential
    ).height_anomaly

    assert height.shape == explicit.shape == np.shape(lat)
    np.testing.assert_array_equal(height.magnitude, explicit.magnitude)


def test_normal_gravity_and_tilt_at_known_geodetic_heights():
    # Construct the sites directly from the ellipsoid normal. At satellite
    # height an unrefined inverse can miss the latitude by about 2e-11 rad.
    phi, h = np.broadcast_arrays(np.deg2rad([[-45], [40]]), [0, 8000, 35_786_000])
    n = GRS80.a.m_as(u.m) / np.sqrt(1 - GRS80.e2 * np.sin(phi) ** 2)
    rho = (n + h) * np.cos(phi)
    z = (n * (1 - GRS80.e2) + h) * np.sin(phi)
    r = np.hypot(rho, z)
    gamma = normal_gravity(phi * u.rad, ellipsoidal_height=h * u.m, field=GRS80)

    delta = 2.0**-16
    field = replace(
        model(), gm=GRS80.gm, radius=GRS80.a, coefficients=Harmonics([1 + delta], [0])
    )
    result = harmonic_reduction(
        field, np.arctan2(z, rho) * u.rad, 17 * u.deg, r * u.m, reference=GRS80
    )

    # A monopole has only a radial derivative. Its north deflection
    # divided by the relative inward disturbance is -sin(phi - psi).
    # Allow a few dozen binary64 rounding steps in the inverse and projection.
    scale = (delta * GRS80.gm / (r * u.m) ** 2 / gamma).m_as(u.dimensionless)
    sine = GRS80.e2 * n * np.sin(phi) * np.cos(phi) / r
    np.testing.assert_allclose(
        result.normal.m_as(gamma.units), gamma.magnitude, rtol=2e-14
    )
    np.testing.assert_allclose(
        result.north_deflection.m_as(u.rad) / scale, -sine, rtol=0, atol=1e-14
    )


def test_equal_radii_on_a_nonrotating_lunar_sphere():
    sphere = LevelEllipsoid(
        Ellipsoid("sphere", "Moon", 1738 * u.km, 0),
        4.9e12 * u.m**3 / u.s**2,
        0 * u.rad / u.s,
    )
    field = replace(
        model(),
        body="Moon",
        gm=sphere.gm,
        radius=sphere.a,
        coefficients=Harmonics([1 + 2.0**-16], [0]),
    )
    radius = 1800 * u.km
    result = harmonic_reduction(
        field, [[-90], [37]] * u.deg, [0, 39, 123] * u.deg, radius, reference=sphere
    )

    # Latitude and the chosen polar meridian cannot affect GM/r².
    # A radial disturbance has zero tilt on a sphere.
    expected = (sphere.gm / radius**2).m_as(u.m / u.s**2)
    assert result.normal.shape == (2, 3)
    np.testing.assert_allclose(result.normal.m_as(u.m / u.s**2), expected, rtol=1e-15)
    np.testing.assert_array_equal(result.deflection.magnitude, np.zeros((2, 3)))


def test_normal_field_uses_physical_point_across_coordinate_surfaces():
    from thegeodesy.geometry import Position
    from thegeodesy.gravity import WGS84
    from thegeodesy.referencing import Epoch

    field = replace(model(), gm=GRS80.gm, radius=GRS80.a)

    def reduce(surface):
        points = [
            Position.from_spherical(
                lat * u.deg,
                17 * u.deg,
                6375000 * u.m,
                ellipsoid=surface,
                frame="F",
                epoch=Epoch(2451545, scale="tt"),
            ).spherical
            for lat in (38, 56)
        ]
        return harmonic_reduction(
            field,
            *(
                np.array([pt[i].nominal.m_as(unit) for pt in points]) * unit
                for i, unit in enumerate((u.rad, u.rad, u.m))
            ),
            reference=WGS84,
        )

    clarke = Ellipsoid(
        "Clarke 1866", "Earth", 6378206.4 * u.m, 1 - 6356583.8 / 6378206.4
    )
    first, second = reduce(WGS84.surface), reduce(clarke)
    for name in ("gravity_disturbance", "height_anomaly", "north_deflection"):
        np.testing.assert_array_equal(
            getattr(first, name).magnitude, getattr(second, name).magnitude
        )


def test_reject_invalid_reference_and_coordinates():
    field = model()
    sites = (0 * u.deg, 0 * u.deg, RADIUS)
    with pytest.raises(ValueError, match="bodies"):
        harmonic_reduction(replace(field, body="Mars"), *sites, reference=GRS80)
    with pytest.raises(ValueError, match="datum"):
        harmonic_reduction(
            field, *sites, reference=GRS80, reference_potential=[0] * u.m**2 / u.s**2
        )
    with pytest.raises(ValueError, match="unmasked"):
        evaluate_model(
            field, u.Quantity(np.ma.array([1.0], mask=True), u.deg), *sites[1:]
        )
