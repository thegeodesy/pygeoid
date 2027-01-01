import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.io._point_results import _point_results
from pygeoid.io._point_rows import _decode_point_rows
from pygeoid.io._point_sites import _point_sites


@pytest.mark.parametrize("identifier", [False, True])
@pytest.mark.parametrize("height", [False, True])
@pytest.mark.parametrize("order", ["lat-lon", "lon-lat"])
def test_rejoin(identifier, height, order):
    row = (
        ("001 " if identifier else "")
        + ("10 20" if order == "lat-lon" else "20 10")
        + (" 0" if height else "")
    )
    rows = _decode_point_rows(
        [row, row],
        identifier=identifier,
        axis_order=order,
        height=height,
        delimiter="whitespace",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
    )
    original, sites = _point_sites(
        rows,
        ellipsoid=Ellipsoid("S", "Earth", 6e6 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=1 * u.m,
    )
    values = ObservationVector(("2", "1"), Quantity.exact([20, 10] * u.m))
    result = _point_results(original, sites, values, unit=u.m)
    assert [r[2].magnitude for r in result] == [10, 20]
    assert result[0][0].height == (0 if height else None)
    assert result[0][0].identifier == ("001" if identifier else None)
    with pytest.raises(ValueError, match="IDs"):
        _point_results(
            original,
            sites,
            ObservationVector(("1", "3"), Quantity.exact([1, 2] * u.m)),
            unit=u.m,
        )


def test_missing_and_converted_observations():
    rows = _decode_point_rows(
        ["1 2", "3 4"],
        identifier=False,
        axis_order="lat-lon",
        height=False,
        delimiter="whitespace",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
    )
    _, sites = _point_sites(
        rows,
        ellipsoid=Ellipsoid("S", "Earth", 6e6 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=1 * u.m,
    )
    values = ObservationVector(
        ("2", "1"), Quantity.exact([2, 3] * u.km), mask=(True, False)
    )
    result = _point_results(rows, sites, values, unit=u.m)
    assert result[0][2] == 3000 * u.m and result[1][2] is None
    with pytest.raises(ValueError):
        _point_results(rows, sites, values, unit=u.s)
