import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.referencing import Epoch

from pygeoid.io._point_rows import _decode_point_rows, _PointRow
from pygeoid.io._point_sites import _point_sites


def test_sites():
    rows = (
        _PointRow(1, "001", 0, 0, 0),
        _PointRow(2, "001", 90, 90, -1),
        _PointRow(3, "001", 0, 0, None),
    )
    kw = dict(
        ellipsoid=Ellipsoid("sphere", "Earth", 6 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=0 * u.m,
    )
    original, sites = _point_sites(rows, **kw)
    assert original == rows and sites.ids == ("1", "2", "3")
    expected = np.array([[6, 0, 0], [0, 0, 5], [6, 0, 0]])
    np.testing.assert_allclose(
        sites.xyz.nominal.m_as(u.m).reshape(-1, 3), expected, rtol=0, atol=1e-14
    )
    _, reverse = _point_sites(reversed(rows), **kw)
    assert reverse.ids == ("3", "2", "1")
    with pytest.raises(ValueError, match="Missing height"):
        _point_sites(rows, **(kw | {"missing_height": None}))


def test_decoded_station_names_and_height_policy():
    rows = _decode_point_rows(
        ["001 0 0", "001 -90 0"],
        identifier=True,
        height=False,
        axis_order="lat-lon",
        delimiter="whitespace",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
    )
    kw = dict(
        ellipsoid=Ellipsoid("sphere", "Earth", 6 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    original, sites = _point_sites(rows, **kw, missing_height=-100 * u.cm)
    assert original == rows and sites.ids == ("1", "2")
    np.testing.assert_allclose(
        sites.xyz.nominal.m_as(u.m).reshape(-1, 3),
        [[5, 0, 0], [0, 0, -5]],
        rtol=0,
        atol=1e-14,
    )
    with pytest.raises(ValueError):
        _point_sites(
            rows,
            **kw,
            missing_height=u.Quantity(np.ma.masked_array(2.0, mask=True), u.m),
        )
    with pytest.raises(ValueError):
        _point_sites(rows, **(kw | {"epoch": None}), missing_height=0 * u.m)
