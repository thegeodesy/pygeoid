"""Independent great-circle buffer checks off equator and off pole."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.referencing import Epoch

from pygeoid.estimation._geographic_holdout import _geographic_holdout

RADIUS = 1000.0
BUFFER = 30.0
SPHERE = Ellipsoid("Synthetic sphere", "Earth", RADIUS * u.m, 0)
EPOCH = Epoch(2451545, scale="tt")


def _sites(records):
    return FieldSites(
        {
            key: Site(
                station,
                Position.from_geodetic(
                    lat * u.deg,
                    lon * u.deg,
                    height * u.m,
                    ellipsoid=SPHERE,
                    frame="F",
                    epoch=EPOCH,
                ),
            )
            for key, station, lat, lon, height in records
        }
    )


def _unit_vector(lat, lon):
    phi, lam = np.deg2rad([lat, lon])
    return np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])


def _distance(first, second):
    a, b = (_unit_vector(*row[2:4]) for row in (first, second))
    return RADIUS * np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)


def _longitude_offset(latitude, distance):
    # For equal-latitude unit vectors, sin(central angle/2) =
    # cos(latitude)*sin(longitude difference/2).
    return np.rad2deg(
        2 * np.arcsin(np.sin(distance / (2 * RADIUS)) / np.cos(np.deg2rad(latitude)))
    )


def _fixtures():
    training = [("T-seam", "S", 35, 179.8, 0), ("T-pole", "P", 89, 0, 0)]
    seam_in = 179.8 + _longitude_offset(35, BUFFER - 0.001) - 360
    seam_out = 179.8 + _longitude_offset(35, BUFFER + 0.001) - 360
    polar_in = _longitude_offset(89, BUFFER - 0.001)
    polar_out = -_longitude_offset(89, BUFFER + 0.001)
    held = [
        ("seam-in", "A", 35, seam_in, 100),
        ("seam-out", "B", 35, seam_out, 0),
        ("polar-in", "C", 89, polar_in, 500),
        ("polar-out", "D", 89, polar_out, 0),
        ("linked-far", "E", 89, polar_out, 50),
        ("linked-near", "S", 35, seam_in, 0),
    ]
    rows = [
        (
            key,
            station,
            ("ancestor",) if key == "linked-far" else (),
            "held",
            True,
            True,
            True,
        )
        for key, station, *_ in held
    ]
    return training, held, rows


@pytest.mark.parametrize("block_size", [1, 2, 20])
def test_non_equatorial_seam_and_off_pole_buffer_both_sides(block_size):
    training, held, rows = _fixtures()
    # Independent vector central angles, without inverse_geodesic or
    # coordinates reconstructed from the implementation's sites.
    matrix = np.array([[_distance(h, t) for t in training] for h in held])
    nearest = np.argmin(matrix, axis=1)
    expected = matrix[np.arange(len(held)), nearest]
    np.testing.assert_allclose(
        expected, [29.999, 30.001, 29.999, 30.001, 30.001, 29.999], atol=2e-10, rtol=0
    )
    assert [training[i][0] for i in nearest] == [
        "T-seam",
        "T-seam",
        "T-pole",
        "T-pole",
        "T-pole",
        "T-seam",
    ]
    result = _geographic_holdout(
        rows,
        _sites(training),
        _sites(held[::-1]),
        training=("ancestor",),
        withheld_strata=("held",),
        training_complete=True,
        minimum_distance=BUFFER * u.m,
        block_size=block_size,
    )
    assert result.ids == tuple(row[0] for row in rows)
    assert result.nearest_training_ids == tuple(training[i][0] for i in nearest)
    # Allow 1e-8 m for binary64 Cartesian/geodetic conversion and
    # geodesic calculation, much smaller than the 0.001 m separation
    # on either side of the requested threshold.
    np.testing.assert_allclose(
        result.nearest_distance.m_as(u.m), expected, atol=1e-8, rtol=0
    )
    np.testing.assert_array_equal(
        result.eligible, [False, True, False, True, False, False]
    )
    separation = "insufficient geographic separation"
    assert result.reasons == (
        (separation,),
        (),
        (separation,),
        (),
        ("training overlap",),
        ("training overlap", separation),
    )


def test_linked_identity_and_invalid_distance_units():
    training, held, rows = _fixtures()
    with pytest.raises((ValueError, TypeError)):
        _geographic_holdout(
            rows,
            _sites(training),
            _sites(held),
            training=("ancestor",),
            withheld_strata=("held",),
            training_complete=True,
            minimum_distance=30 * u.s,
        )
