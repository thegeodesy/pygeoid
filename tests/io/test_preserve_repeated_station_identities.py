from io import StringIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.referencing import Epoch

from pygeoid.io._point_input import _point_input


@pytest.fixture
def layout():
    return dict(
        roles=("id", "longitude", "height", "latitude"),
        angle_unit=u.deg,
        height_unit=u.km,
        delimiter=",",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
        ellipsoid=Ellipsoid("sphere", "Earth", 6000 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=None,
        max_rows=5,
        line_limit=100,
    )


def test_station_ids_distinct_from_evaluation_rows(layout):
    # Two physically identical evaluations and a third at another height.
    # A numeric-looking station alias is not an evaluation row number.
    text = " 003 , 0 , 0 , 0 \r\n\r\n003,0,0,0\n003,0,1,0\n"
    rows, sites = _point_input(StringIO(text), **layout)
    assert tuple(r.row for r in rows) == (1, 3, 4)
    assert tuple(r.identifier for r in rows) == ("003", "003", "003")
    assert tuple(r.height for r in rows) == (0.0, 0.0, 1000.0)
    assert sites.ids == ("1", "3", "4")
    assert tuple(s.id for s in sites.points.values()) == ("003", "003", "003")
    assert all(s.position.frame == "F" for s in sites.points.values())
    assert all(s.position.epoch == layout["epoch"] for s in sites.points.values())
    # Independent spherical relation at zero latitude and longitude: X=R+h.
    np.testing.assert_allclose(
        sites.xyz.nominal.m_as(u.m).reshape(-1, 3),
        [[6000, 0, 0], [6000, 0, 0], [7000, 0, 0]],
        rtol=0,
        atol=1e-11,
    )
    with pytest.raises(ValueError, match="Duplicate identifier"):
        _point_input(StringIO(text), **(layout | {"duplicate_ids": "reject"}))


def test_missing_height_and_epoch_are_explicit(layout):
    layout = layout | {
        "roles": ("latitude", "id", "longitude"),
        "delimiter": "whitespace",
        "missing_height": 200 * u.m,
    }
    text = " 0   A  0\n \t\n 0 A 0 "
    rows, sites = _point_input(StringIO(text), **layout)
    assert tuple(r.height for r in rows) == (None, None)
    assert sites.ids == ("1", "3")
    np.testing.assert_allclose(
        sites.xyz.nominal.m_as(u.m).reshape(-1, 3),
        [[6200, 0, 0], [6200, 0, 0]],
        rtol=0,
        atol=1e-11,
    )
    for key in ("missing_height", "epoch"):
        with pytest.raises(ValueError):
            _point_input(StringIO(text), **(layout | {key: None}))


@pytest.mark.parametrize("name", ["A B", "A;B", ""])
def test_ambiguous_identifier(layout, name):
    with pytest.raises(ValueError):
        _point_input(StringIO(f"{name},0,0,0"), **layout)
