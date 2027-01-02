"""Synthetic independent row, seam, mask and pole table checks."""

from io import StringIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, LocalFrame
from thegeodesy.referencing import Epoch

from pygeoid.io._grid_point_rows import _grid_point_rows
from pygeoid.io._grid_request import GridRequest
from pygeoid.io._point_layout import PointTable


@pytest.fixture
def reference():
    return dict(
        ellipsoid=Ellipsoid("Sphere", "Earth", 6000 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )


@pytest.mark.parametrize("block_size", [1, 2, 4, 6, 10])
@pytest.mark.parametrize("wrap", ["none", "minus180"])
def test_descending_latitude_poles_and_seam_hand_table(reference, block_size, wrap):
    grid = GridRequest(
        west=0,
        east=360,
        south=0,
        north=90,
        step=(180, 90),
        latitude_order="descending",
        wrap=wrap,
    )
    heights = np.array([[0, 1, 0], [3, 4, 3]]) * u.km
    mask = np.array([[False, True, True], [False, False, True]])
    blocks = list(
        _grid_point_rows(grid, heights, **reference, block_size=block_size, mask=mask)
    )
    assert all(len(block.table.rows) <= block_size for block in blocks)
    rows = tuple(row for block in blocks for row in block.table.rows)
    # Hand table: latitude decreases first, longitude traverses east
    # within each row. Retain both copies of the repeated seam.
    middle, last = (180, 360) if wrap == "none" else (-180, 0)
    hand = [
        (1, "0", 90, 0, 0),
        (2, "1", 90, middle, 1000),
        (3, "2", 90, last, 0),
        (4, "3", 0, 0, 3000),
        (5, "4", 0, middle, 4000),
        (6, "5", 0, last, 3000),
    ]
    assert [
        (r.row, r.identifier, r.latitude, r.longitude, r.height) for r in rows
    ] == hand
    assert tuple(i for block in blocks for i in block.grid_ids) == (0, 1, 2, 3, 4, 5)
    assert tuple(i for block in blocks for i in block.physical_ids) == (
        0,
        1,
        0,
        3,
        4,
        3,
    )
    assert tuple(v for block in blocks for v in block.unwrapped) == (
        0,
        180,
        360,
        0,
        180,
        360,
    )
    assert tuple(v for block in blocks for v in block.mask) == (
        False,
        True,
        True,
        False,
        False,
        True,
    )

    # Independently load the same manually specified table with the
    # ordinary point reader (not the grid helper).
    text = "\n".join(f"{name} {lat} {lon} {h}" for _, name, lat, lon, h in hand)
    expected = PointTable.from_stream(
        StringIO(text),
        roles=("id", "latitude", "longitude", "height"),
        angle_unit=u.deg,
        height_unit=u.m,
        delimiter="whitespace",
        longitude_bounds=(0, 360) if wrap == "none" else (-180, 180),
        duplicate_ids="reject",
        missing_height=None,
        max_rows=6,
        line_limit=100,
        **reference,
    )
    assert rows == expected.rows
    assert tuple(key for block in blocks for key in block.table.sites.ids) == (
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
    )
    assert tuple(
        point.id for block in blocks for point in block.table.sites.points.values()
    ) == ("0", "1", "2", "3", "4", "5")
    xyz = np.concatenate(
        [block.table.sites.xyz.nominal.m_as(u.m).reshape(-1, 3) for block in blocks]
    )
    # Independent spherical relation R+h at pole/equator. Numerical
    # tolerance 2e-11 m covers trig roundoff at 10000 m radius.
    np.testing.assert_allclose(
        xyz,
        [
            [0, 0, 6000],
            [0, 0, 7000],
            [0, 0, 6000],
            [9000, 0, 0],
            [-10000, 0, 0],
            [9000, 0, 0],
        ],
        atol=2e-11,
        rtol=0,
    )
    np.testing.assert_allclose(
        xyz, expected.sites.xyz.nominal.m_as(u.m).reshape(-1, 3), atol=2e-11, rtol=0
    )
    assert all(
        point.position.frame == reference["frame"]
        and point.position.epoch == reference["epoch"]
        for block in blocks
        for point in block.table.sites.points.values()
    )

    meridians = {
        key: value.m_as(u.deg)
        for block in blocks
        for key, value in block.pole_longitudes.items()
    }
    assert meridians == {"1": 0, "2": -180, "3": 0}
    # At the north pole, NED local axes at 0 and 180 degrees point
    # respectively in opposite horizontal directions, despite the
    # same geodetic latitude. Down is -Z in both.
    expected_axes = {
        "1": [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        "2": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    }
    for block in blocks:
        for key, meridian in block.pole_longitudes.items():
            if key in expected_axes:
                local = LocalFrame(
                    block.table.sites.points[key].position,
                    axes="NED",
                    pole_longitude=meridian,
                )
                np.testing.assert_allclose(
                    local.matrix, expected_axes[key], atol=2e-15, rtol=0
                )
    assert mask.tolist() == [[False, True, True], [False, False, True]]
    np.testing.assert_array_equal(heights.m_as(u.km), [[0, 1, 0], [3, 4, 3]])


def test_cross_antimeridian_and_south_pole(reference):
    grid = GridRequest(
        west=170,
        east=-170,
        south=-90,
        north=-90,
        step=(10, 1),
        latitude_order="descending",
        wrap="minus180",
    )
    first, last = _grid_point_rows(grid, 2 * u.m, **reference, block_size=2)
    assert [row.longitude for row in first.table.rows + last.table.rows] == [
        170,
        -180,
        -170,
    ]
    assert first.unwrapped + last.unwrapped == (170, 180, 190)
    assert first.physical_ids + last.physical_ids == (0, 1, 2)
    assert first.mask + last.mask == (False, False, False)
    assert {
        key: value.m_as(u.deg)
        for block in (first, last)
        for key, value in block.pole_longitudes.items()
    } == {"1": 170, "2": -180, "3": -170}


def test_single_node_masked_still_has_row_and_height(reference):
    grid = GridRequest(
        west=230,
        east=230,
        south=0,
        north=0,
        step=1,
        latitude_order="ascending",
    )
    (block,) = _grid_point_rows(
        grid, 1.5 * u.km, **reference, block_size=1, mask=[[True]]
    )
    (row,) = block.table.rows
    assert (row.row, row.identifier, row.longitude, row.height) == (1, "0", 230, 1500)
    assert block.mask == (True,)
    assert block.physical_ids == (0,) and block.grid_ids == (0,)
    assert block.unwrapped == (230,)
    assert not block.pole_longitudes


def test_dropped_seam_and_nonpolar_rows(reference):
    grid = GridRequest(
        west=0,
        east=360,
        south=-45,
        north=45,
        step=(180, 90),
        latitude_order="ascending",
        seam="drop",
    )
    (block,) = _grid_point_rows(grid, 0 * u.m, **reference, block_size=10)
    assert [row.latitude for row in block.table.rows] == [-45, -45, 45, 45]
    assert [row.longitude for row in block.table.rows] == [0, 180, 0, 180]
    assert block.grid_ids == block.physical_ids == (0, 1, 2, 3)
    assert not block.pole_longitudes


@pytest.mark.parametrize(
    "changes",
    [
        dict(block_size=0),
        dict(block_size=True),
        dict(mask=[[False]]),
        dict(mask=[[0, 1], [1, 0]]),
        dict(height=[0, 1] * u.m),
        dict(height=float("nan") * u.m),
        dict(height=1 * u.s),
    ],
)
def test_invalid_grid_geometry_or_mask(reference, changes):
    grid = GridRequest(
        west=0, east=1, south=0, north=1, step=1, latitude_order="ascending"
    )
    with pytest.raises((ValueError, TypeError)):
        list(
            _grid_point_rows(
                grid, **(reference | dict(height=0 * u.m, block_size=2) | changes)
            )
        )


def test_invalid_request(reference):
    with pytest.raises(ValueError, match="explicit grid request"):
        list(_grid_point_rows(None, 0 * u.m, **reference, block_size=1))
