import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.io._point_results import _point_table_field
from pygeoid.models import GlobalGravityModel


@pytest.mark.parametrize("ident", [False, True])
@pytest.mark.parametrize("height", [False, True])
@pytest.mark.parametrize("order", ["lat-lon", "lon-lat"])
def test_table(ident, height, order):
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    row = (
        ("x " if ident else "")
        + ("0 30" if order == "lat-lon" else "30 0")
        + (" 0" if height else "")
    )
    layout = dict(
        identifier=ident,
        height=height,
        axis_order=order,
        delimiter="whitespace",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
    )
    rows, sites, result = _point_table_field(
        m,
        [row, row],
        layout=layout,
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=0 * u.m,
        tide_system="zero-tide",
        mask=[False, True],
        potential_unit=u.m**2 / u.s**2,
        acceleration_unit=u.cm / u.s**2,
    )
    assert result[0][0][2].magnitude == pytest.approx(2)
    assert all(v[1][2] is None for v in result)
    assert rows[0].height == (0 if height else None)
    assert result[-1][0][2].m_as(u.cm / u.s**2) == pytest.approx(100, rel=3e-15)
    assert result[1][0][2].m_as(u.cm / u.s**2) == pytest.approx(-50 * 3**0.5, rel=3e-15)
