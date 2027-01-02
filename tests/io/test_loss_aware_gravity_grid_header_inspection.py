import io

import pytest

from pygeoid.io._gdf_header import read_gdf_header

HEADER = """Grid File
product_type gravity_field
modelname Synthetic
functional geoid
unit meter
long_lat_unit degree
latlimit_north 1.25
latlimit_south 1
longlimit_west 350
longlimit_east 350.50
gridstep 0.25
latitude_parallels 2
longitude_parallels 3
number_of_gridpoints 6
gapvalue 999.0000
grid_format long_lat_value

longitude latitude geoid
[deg.] [deg.] [meter]
end_of_head =======
"""


def test_preserve_source_geometry_and_units():
    raw = HEADER.replace("\n", "\r\n")
    stream = io.StringIO(raw + "350 1.25 0\r\n")
    info = read_gdf_header(stream)
    assert "".join(info.lines) == raw
    assert (info.west, info.east, info.south, info.north) == (350, 350.5, 1, 1.25)
    assert info.step == 0.25 and info.shape == (2, 3)
    assert info.columns == ("longitude", "latitude", "geoid")
    assert info.units == ("deg.", "deg.", "meter")
    assert info.functional == "geoid" and info.unit == "meter"
    assert info.registration is None
    assert dict(info.declarations)["gapvalue"] == "999.0000"
    assert stream.readline() == "350 1.25 0\r\n"


@pytest.mark.parametrize(
    "old,new",
    [
        ("gridstep 0.25", "gridstep 0.25\ngridstep 0.25"),
        ("gridstep 0.25", "gridstep 0"),
        ("gridstep 0.25", "gridstep nan"),
        ("gridstep 0.25", "gridstep 1"),
        ("latlimit_north 1.25", "latlimit_north 91"),
        ("longitude_parallels 3", "longitude_parallels 2"),
        ("number_of_gridpoints 6", "number_of_gridpoints 7"),
        ("longitude latitude geoid", "latitude longitude geoid"),
        ("[deg.] [deg.] [meter]", "[deg.] [rad] [meter]"),
        ("[deg.] [deg.] [meter]", "[deg.] [deg.] [mgal]"),
        ("grid_format long_lat_value", "grid_format long_lat_height_value"),
        ("grid_format long_lat_value", "max_degree 2"),
        ("end_of_head =======", ""),
        ("unit meter", "unit meter\nunit meter"),
    ],
)
def test_refuse_inconsistent_metadata(old, new):
    with pytest.raises(ValueError):
        read_gdf_header(io.StringIO(HEADER.replace(old, new)))


def test_coefficient_header_is_not_a_sample():
    with pytest.raises(ValueError):
        read_gdf_header(
            io.StringIO(
                "product_type gravity_field\nmodelname X\nmax_degree 0\n"
                "earth_gravity_constant 4\nradius 2\nend_of_head\ngfc 0 0 1 0\n"
            )
        )


@pytest.mark.parametrize("extra", ["\n", "gfc 0 0 1 0\n", "gfct 0 0 1 0 20000101\n"])
def test_mixed_headers_and_multiple_physical_lines(extra):
    lines = HEADER.splitlines(keepends=True)
    if extra == "\n":
        lines[-1] += extra
    else:
        lines.insert(2, extra)
    with pytest.raises(ValueError):
        read_gdf_header(lines)
