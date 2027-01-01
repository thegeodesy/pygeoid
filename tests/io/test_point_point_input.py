from io import StringIO

import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.referencing import Epoch

from pygeoid.io._point_input import _point_input


def test_columns():
    kw = dict(
        roles=("longitude", "id", "latitude"),
        angle_unit=u.rad,
        height_unit=u.km,
        delimiter=",",
        longitude_bounds=(-180, 180),
        duplicate_ids="reject",
        ellipsoid=Ellipsoid("s", "Earth", 6 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=0 * u.m,
        max_rows=3,
        line_limit=100,
    )
    rows, sites = _point_input(StringIO("0,A,0\n\n0,B,0\n"), **kw)
    assert sites.ids == ("1", "3") and rows[0].height is None
    assert rows[0].identifier == "A" and rows[1].identifier == "B"
    for s in ("0,A,0,1", "0,A,0\n0,A,0", "0,A,2"):
        with pytest.raises(ValueError):
            _point_input(StringIO(s), **kw)
    with pytest.raises(ValueError):
        _point_input(StringIO("0,A,0"), **(kw | dict(missing_height=None)))
    with pytest.raises(ValueError):
        _point_input(StringIO("0,A,0"), **(kw | dict(duplicate_ids="ignore")))
    with pytest.raises(ValueError):
        _point_input(StringIO("0,A,1.57079632679489669"), **kw)
