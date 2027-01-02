from math import pi

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._basin_fractions import _basin_fractions


def register(lat, lon, fractions, **kwargs):
    defaults = dict(radius=2 * u.m, frame="F", body="Sphere")
    return _basin_fractions(
        range(len(lat)), lat * u.deg, lon * u.deg, fractions, **(defaults | kwargs)
    )


def test_global_and_empty():
    lat = [[-90, 0], [-90, 0], [0, 90], [0, 90]]
    lon = [[-180, 0], [0, 180]] * 2
    fine, coarse = register(lat, lon, [0.5, 0, 1, 0.25])
    assert coarse is None
    np.testing.assert_allclose(fine.areas.m_as(u.m**2), [4 * pi] * 4, rtol=3e-14)
    assert fine.total.m_as(u.m**2) == pytest.approx(7 * pi, rel=3e-14)
    np.testing.assert_allclose(fine.weights, np.array([0.5, 0, 1, 0.25]) / 1.75)
    assert fine.body == "Sphere" and fine.frame == "F"
    empty, _ = register(lat, lon, [0] * 4)
    assert empty.total == 0 * u.m**2 and empty.weights is None
    np.testing.assert_array_equal(empty.basin_areas.m_as(u.m**2), np.zeros(4))


def test_nested_antimeridian_caps_and_area_conservation():
    lat = [[-30, 30], [-30, 30], [30, 90], [30, 90]]
    lon = [[170, 180], [-180, -170], [170, -170], [-170, 170]]
    parents = (
        ["seam", "cap"],
        [[-30, 30], [30, 90]] * u.deg,
        [[170, -170], [-180, 180]] * u.deg,
    )
    mapping = {0: "seam", 1: "seam", 2: "cap", 3: "cap"}
    fine, coarse = register(
        lat, lon, [0, 1, 0.25, 0.75], parents=parents, parent_for_cell=mapping
    )
    expected = np.array([2 * pi / 9, 2 * pi / 9, 2 * pi / 9, 34 * pi / 9])
    np.testing.assert_allclose(fine.areas.m_as(u.m**2), expected, rtol=3e-14)
    np.testing.assert_allclose(
        coarse.areas.m_as(u.m**2), [4 * pi / 9, 4 * pi], rtol=3e-14
    )
    np.testing.assert_allclose(
        coarse.fractions, [0.5, (0.25 * 2 + 0.75 * 34) / 36], atol=2e-15
    )
    assert coarse.total.m_as(u.m**2) == pytest.approx(
        fine.total.m_as(u.m**2), rel=3e-14
    )
    np.testing.assert_allclose(
        coarse.weights, [sum(fine.weights[:2]), sum(fine.weights[2:])], rtol=3e-14
    )
    _, empty = register(lat, lon, [0] * 4, parents=parents, parent_for_cell=mapping)
    assert empty.total == 0 * u.m**2 and empty.weights is None


def test_narrow_polar_cap_and_alternate_units():
    fine, _ = _basin_fractions(
        ["cap"],
        [[89.999999, 90]] * u.deg,
        [[-pi, pi]] * u.rad,
        [1],
        radius=0.002 * u.km,
        frame="F",
        body="Sphere",
    )
    # Independently use cap area 4*pi*R²*sin²(colatitude/2).
    expected = 16 * pi * np.sin(np.deg2rad((90 - 89.999999) / 2)) ** 2
    assert fine.total.m_as(u.m**2) == pytest.approx(expected, rel=3e-14)


@pytest.mark.parametrize(
    "lat, lon, f",
    [
        ([[0, 10], [0, 10]], [[170, -170], [175, 180]], [1, 0]),
        ([[0, 10], [0, 10]], [[170, 180], [170, -180]], [1, 0]),
        ([[0, 10]], [[180, -180]], [1]),
        ([[0, 10]], [[0, 0]], [1]),
        ([[0, 10]], [[0, 181]], [1]),
        ([[0, 91]], [[0, 10]], [1]),
        ([[10, 0]], [[0, 10]], [1]),
        ([[0, np.nan]], [[0, 10]], [1]),
        ([[0, 10]], [[0, 10]], [np.nan]),
        ([[0, 10]], [[0, 10]], [True]),
        ([[0, 10]], [[0, 10]], [1.01]),
        ([[0, 10]], [[0, 10]], [-0.01]),
        ([[0, 10]], [[0, 10]], []),
    ],
)
def test_invalid_geometry_and_fractions(lat, lon, f):
    with pytest.raises(ValueError):
        register(lat, lon, f)


@pytest.mark.parametrize(
    "longitude, mapping",
    [
        ([[0, 4], [5, 10]], {0: "P", 1: "P"}),  # gap
        ([[0, 6], [5, 10]], {0: "P", 1: "P"}),  # overlap
        ([[1, 6], [6, 11]], {0: "P", 1: "P"}),  # equal areas, shifted geometry
        ([[0, 5], [5, 10]], {0: "P"}),  # omitted child
        ([[0, 5], [5, 10]], {0: "P", 1: "unknown"}),
    ],
)
def test_invalid_partition(longitude, mapping):
    with pytest.raises(ValueError):
        register(
            [[0, 10]] * 2,
            longitude,
            [0, 0],
            parents=(["P"], [[0, 10]] * u.deg, [[0, 10]] * u.deg),
            parent_for_cell=mapping,
        )


def test_identity_units_and_radius():
    args = dict(
        latitude_bounds=[[0, 10]] * u.deg,
        longitude_bounds=[[0, 10]] * u.deg,
        fractions=[1],
        cell_ids=["a"],
        radius=2 * u.m,
        frame="F",
        body="Sphere",
    )
    for key, value in [
        ("latitude_bounds", [[0, 10]]),
        ("longitude_bounds", [[0, 10]]),
        ("radius", 2),
        ("radius", 0 * u.km),
        ("radius", -2 * u.m),
        ("radius", [2] * u.m),
        ("frame", ""),
        ("fractions", [1] * u.dimensionless),
        ("fractions", np.ma.array([1], mask=[True])),
    ]:
        with pytest.raises((ValueError, TypeError)):
            _basin_fractions(**(args | {key: value}))
    with pytest.raises(ValueError):
        _basin_fractions(
            **(
                args
                | dict(
                    cell_ids=["a", "a"],
                    latitude_bounds=[[0, 10], [10, 20]] * u.deg,
                    longitude_bounds=[[0, 10]] * 2 * u.deg,
                    fractions=[1, 1],
                )
            )
        )
