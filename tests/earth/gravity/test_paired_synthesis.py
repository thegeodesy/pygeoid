"""Paired observations and gridded harmonic synthesis."""

import astropy.units as u
import numpy as np
import pytest

pytest.importorskip("pyshtools")

from thegeodesy.gravity import GRS80

from pygeoid.earth.gravity.ggm import GlobalGravityFieldModel, SHGravPotential
from pygeoid.geometry import Position

RADIUS = 6_371_000 * u.m


def model(*, zonal=False):
    # Fully normalised zonal terms give downward gravity 4 + 16 P2(sin lat)
    # in microgals on the reference sphere, without centrifugal acceleration.
    coefficients = np.zeros((2, 3, 3)) * u.one
    coefficients[0, 0, 0] = 1
    coefficients[0, 2, 0] = 16 / (3 * np.sqrt(5) * 4)
    if not zonal:
        coefficients[:, 2, 2] = [0.03, -0.07]
    return SHGravPotential(coefficients, 4 * u.uGal * RADIUS**2, RADIUS)


def test_equal_radius_preserves_order_and_repeated_sites():
    field = model(zonal=True)
    lat = np.array([0, 30, 60, 45])
    expected = np.array([-4, 2, 14, 8])

    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 3, 0]):
        sites = Position.from_spherical(lat[order] * u.deg, -106 * u.deg, RADIUS)
        gravity = -field.r_derivative(sites).to_value(u.uGal)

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
    sites = Position.from_spherical(lat, lon, radius)
    coordinates = np.broadcast_arrays(lat, lon, radius, subok=True)
    shape = coordinates[0].shape

    for evaluate in (
        field.potential,
        field.r_derivative,
        field.lat_derivative,
        field.lon_derivative,
        lambda point: field.differential(point).d_distance,
    ):
        batch = evaluate(sites)
        expected = [
            evaluate(Position.from_spherical(*xyz)).to_value(batch.unit)
            for xyz in zip(*(a.flat for a in coordinates), strict=True)
        ]

        assert batch.shape == shape
        np.testing.assert_allclose(batch.value, np.reshape(expected, shape), rtol=5e-15)


def test_radius_in_kilometres():
    field = model()
    sites = Position.from_spherical([25, 45], [5, 15], RADIUS.to(u.km))
    metres = Position.from_spherical([25, 45], [5, 15], RADIUS)

    np.testing.assert_allclose(
        field.potential(sites).value, field.potential(metres).value, rtol=5e-15
    )


@pytest.mark.parametrize("lat", [[25], [[25], [45]]])
def test_height_anomaly_preserves_singleton_axes(lat):
    from thegeodesy import u as units

    a = GRS80.a.m_as(units.m) * u.m
    gm = GRS80.gm.m_as(units.m**3 / units.s**2) * u.m**3 / u.s**2
    coefficients = np.zeros((2, 11, 11)) * u.one
    coefficients[0, 0, 0] = 1
    field = GlobalGravityFieldModel(coefficients, gm, a, ell=GRS80)
    sites = Position.from_spherical(lat, 5, a)

    height = field.height_anomaly_ell(sites)
    referenced = field.height_anomaly_ell(
        sites,
        ref_pot=GRS80.surface_potential.m_as(units.m**2 / units.s**2) * u.m**2 / u.s**2,
    )

    assert height.shape == referenced.shape == np.shape(lat)
    np.testing.assert_array_equal(height.value, referenced.value)


def test_normal_field_uses_physical_point_across_coordinate_surfaces():
    from thegeodesy.gravity import WGS84

    from pygeoid.geometry.surfaces import Ellipsoid

    coefficients = np.zeros((2, 11, 11)) * u.one
    coefficients[0, 0, 0] = 1
    coefficients[0, 2, 0] = -0.001 / np.sqrt(5)
    model = GlobalGravityFieldModel(
        coefficients, 3986005e8 * u.m**3 / u.s**2, 6378137 * u.m, ell=WGS84
    )
    first = Position.from_spherical([38, 56], 17, 6375000 * u.m, ell=Ellipsoid("WGS84"))
    second = Position.from_spherical(
        [38, 56], 17, 6375000 * u.m, ell=Ellipsoid("clrk66")
    )

    for evaluate in (
        model.gravity_disturbance,
        model.height_anomaly_ell,
        model.vertical_deflection_ns,
    ):
        np.testing.assert_array_equal(evaluate(first).value, evaluate(second).value)
