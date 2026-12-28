"""Paired observations and gridded harmonic synthesis."""

import astropy.units as u
import numpy as np
import pytest

pytest.importorskip("pyshtools")

from pygeoid.earth.gravity.ggm import GlobalGravityFieldModel, SHGravPotential
from pygeoid.earth.gravity.normal import LevelEllipsoid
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
    ell = LevelEllipsoid("GRS80")
    coefficients = np.zeros((2, 11, 11)) * u.one
    coefficients[0, 0, 0] = 1
    field = GlobalGravityFieldModel(coefficients, ell.gm, ell.a, ell=ell)
    sites = Position.from_spherical(lat, 5, ell.a, ell=ell)

    height = field.height_anomaly_ell(sites)
    referenced = field.height_anomaly_ell(sites, ref_pot=ell.surface_potential)

    assert height.shape == referenced.shape == np.shape(lat)
    np.testing.assert_array_equal(height.value, referenced.value)
