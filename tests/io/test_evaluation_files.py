"""Independent synthetic calculator result fixtures, offline."""

from io import StringIO

import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.io import EvaluationResult
from pygeoid.io._grid_axes import _grid_axes
from pygeoid.io._grid_nodes import _grid_nodes
from pygeoid.io._point_layout import PointTable

CSV = dict(
    format="csv",
    coordinates={"longitude": u.deg, "height": u.m},
    quantities={"geoid": u.cm, "down": u.m / u.s**2},
    missing="NA",
    expected_rows=2,
    line_limit=1024,
)
GDF = dict(
    format="gdf",
    coordinates={"longitude": u.deg, "latitude": u.deg},
    quantities={"geoid": u.m},
    missing=None,
    expected_rows=4,
    line_limit=100,
    coordinate_tolerance=1e-10,
)
HEADER = """Grid File
product_type gravity_field
modelname Synthetic
functional geoid
unit meter
long_lat_unit degree
latlimit_north 1.25
latlimit_south 1
longlimit_west 350
longlimit_east 350.25
gridstep 0.25
latitude_parallels 2
longitude_parallels 2
number_of_gridpoints 4
gapvalue 999.0000
grid_format long_lat_value
longitude latitude geoid
[deg.] [deg.] [meter]
end_of_head =======
"""
DATA = "350.25 1.25 -1.25e-2\n350 1 999.0\n350.25 1 0\n350 1.25 2.5\n"


def test_csv_explicit_order_and_identity(tmp_path):
    path = tmp_path / "results.txt"
    content = (
        f"id,longitude [{u.deg}],height [{u.m}],geoid [{u.cm}],"
        f"down [{u.m / u.s**2}]\n"
        "001,350,NA,1.25e-2,-2\n"
        '"station,2",180,0,NA,NA\n'
    )
    path.write_text(content)
    result = EvaluationResult.from_file(path, **CSV)
    a, b = result.rows
    assert tuple(result.quantities) == ("geoid", "down")
    assert a[0]["ids"] == "001" and b[0]["ids"] == "station,2"
    assert a[0]["longitude"].m_as(u.deg) == 350
    assert a[0]["height"] is None and b[0]["height"].m_as(u.m) == 0
    assert a[1][0].m_as(u.m) == pytest.approx(0.000125, abs=1e-18, rel=0)
    assert a[1][1].m_as(u.m / u.s**2) == -2
    assert b[1] == (None, None) and b[0]["missing"]
    out = tmp_path / "new.csv"
    assert result.to_file(out, format="csv") == 2
    assert EvaluationResult.from_file(out, **CSV) == result


def test_gdf_roundtrip_in_literal_order(tmp_path):
    path = tmp_path / "result.gdf"
    path.write_bytes((HEADER + DATA).replace("\n", "\r\n").encode())
    result = EvaluationResult.from_file(path, **GDF)
    assert result.header.registration is None
    assert dict(result.header.declarations)["modelname"] == "Synthetic"
    assert tuple(result.header.units) == ("deg.", "deg.", "meter")
    assert [node["ids"] for node, _ in result.rows] == ["0", "1", "2", "3"]
    assert [node["longitude"].m_as(u.deg) for node, _ in result.rows] == [
        350.25,
        350,
        350.25,
        350,
    ]
    assert [node["latitude"].m_as(u.deg) for node, _ in result.rows] == [
        1.25,
        1,
        1,
        1.25,
    ]
    assert [v[0].m_as(u.m) if v[0] is not None else None for _, v in result.rows] == [
        -0.0125,
        None,
        0,
        2.5,
    ]
    out = tmp_path / "out.gdf"
    assert result.to_file(out, format="gdf") == 4
    assert out.read_bytes().startswith(HEADER.replace("\n", "\r\n").encode())
    assert EvaluationResult.from_file(out, **GDF) == result


@pytest.mark.parametrize(
    "data",
    [
        DATA.replace("350 1.25", "350 1"),
        DATA.replace("350 1.25", "350.125 1.25"),
        DATA.replace("350 1.25", "-10 1.25"),
        DATA.replace("2.5", "NaN"),
        DATA.replace("2.5", "1e-999"),
        DATA.replace("2.5", "1e999"),
        DATA.replace("2.5", "999.000000000000000001"),
        DATA.replace("2.5", "2.5 3"),
        DATA.splitlines()[0],
        DATA + DATA,
    ],
)
def test_invalid_gdf_samples(tmp_path, data):
    path = tmp_path / "invalid.gdf"
    path.write_text(HEADER + data)
    with pytest.raises(ValueError):
        EvaluationResult.from_file(path, **GDF)


@pytest.mark.parametrize(
    "options",
    [
        {"expected_rows": 3},
        {"quantities": {"geoid": u.cm}},
        {"coordinate_tolerance": 0.125},
        {"coordinate_tolerance": None},
        {"line_limit": 15},
        {"missing": "999"},
        {"coordinates": {"latitude": u.deg, "longitude": u.deg}},
    ],
)
def test_independent_gdf_schema(tmp_path, options):
    path = tmp_path / "invalid.gdf"
    path.write_text(HEADER + DATA)
    with pytest.raises(ValueError):
        EvaluationResult.from_file(path, **(GDF | options))


def test_coefficient_document_is_not_calculator_output(tmp_path):
    path = tmp_path / "model.gfc"
    path.write_text(
        "product_type gravity_field\nmax_degree 0\nend_of_head\ngfc 0 0 1 0\n"
    )
    for schema in (CSV, GDF):
        with pytest.raises(ValueError):
            EvaluationResult.from_file(path, **schema)


def test_point_join_and_provenance_loss_is_explicit(tmp_path):
    table = PointTable.from_stream(
        StringIO("001 350 1\n\n001 180 2\n"),
        roles=("id", "longitude", "latitude"),
        angle_unit=u.deg,
        height_unit=u.m,
        delimiter="whitespace",
        longitude_bounds=(0, 360),
        duplicate_ids="allow",
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=0 * u.m,
        max_rows=10,
        line_limit=100,
    )
    channels = {
        "geoid": ObservationVector(("3", "1"), Quantity.exact([2, 1] * u.m)),
        "down": ObservationVector(
            ("1", "3"), Quantity.exact([-2, 0] * u.m / u.s**2), [False, True]
        ),
    }
    result = EvaluationResult.from_points(
        table,
        channels,
        units=CSV["quantities"],
        coordinates=CSV["coordinates"],
        missing="NA",
        mask_reasons={"down": {"3": "synthetic exclusion"}},
    )
    assert [row.identifier for row, _, _ in result.point_metadata] == ["001", "001"]
    assert result.point_metadata[1][2] == {"down": "synthetic exclusion"}
    assert result.rows[0][1][0].m_as(u.cm) == 100
    assert result.rows[1][1][0].m_as(u.cm) == 200
    assert result.rows[1][1][1] is None
    path = tmp_path / "points.csv"
    with pytest.raises(ValueError, match="provenance"):
        result.to_file(path, format="csv")
    assert not path.exists()
    with pytest.raises(ValueError, match="provenance"):
        result.to_file(path, format="csv", allow_metadata_loss="false")
    assert not path.exists()
    result.to_file(path, format="csv", allow_metadata_loss=True)
    restored = EvaluationResult.from_file(path, **CSV)
    assert restored.rows == result.rows and not restored.point_metadata


def test_grid_join_retains_seam_ids_and_masks(tmp_path):
    axes = _grid_axes(
        0,
        360,
        0,
        0,
        180,
        1,
        latitude_order="ascending",
        endpoint="inclusive",
        seam="keep",
        wrap="none",
        max_nodes=3,
    )
    blocks = list(_grid_nodes(axes, 0 * u.m, block_size=2, mask=[[False, True, False]]))
    groups = [
        {
            "geoid": ObservationVector(
                tuple(str(i) for i in block["ids"][::-1]),
                Quantity.exact((1 + block["ids"][::-1]) * u.m),
            )
        }
        for block in blocks
    ]
    schema = dict(
        coordinates={"longitude": u.deg},
        quantities={"geoid": u.cm},
        missing="NA",
        expected_rows=3,
    )
    result = EvaluationResult.from_grid(blocks, groups, **schema)
    assert [node["ids"] for node, _ in result.rows] == ["0", "1", "2"]
    assert [node["longitude"].m_as(u.deg) for node, _ in result.rows] == [0, 180, 360]
    assert [v[0].m_as(u.cm) if v[0] is not None else None for _, v in result.rows] == [
        100,
        None,
        300,
    ]
    path = tmp_path / "grid.csv"
    assert result.to_file(path, format="csv") == 3
    assert (
        EvaluationResult.from_file(path, format="csv", line_limit=100, **schema)
        == result
    )


def test_interrupted_output_preserves_destination(tmp_path, monkeypatch):
    path = tmp_path / "result.gdf"
    path.write_text(HEADER + DATA)
    result = EvaluationResult.from_file(path, **GDF)
    before = path.read_bytes()

    def fail(self, stream):
        stream.write("partial output")
        raise OSError("synthetic interruption")

    monkeypatch.setattr(EvaluationResult, "_write_gdf", fail)
    with pytest.raises(OSError, match="interruption"):
        result.to_file(path, format="gdf")
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "data",
    [
        "001,350,NA,1e-999,-2\n002,180,0,NA,NA\n",
        "001,350,NA,1,-2\n001,180,0,NA,NA\n",
        "001,350,NA,1,-2\n",
        "001,350,NA,1,-2,extra\n002,180,0,NA,NA\n",
        "001,350,NA,inf,-2\n002,180,0,NA,NA\n",
    ],
)
def test_invalid_csv_records(tmp_path, data):
    path = tmp_path / "bad.csv"
    path.write_text(
        f"id,longitude [{u.deg}],height [{u.m}],geoid [{u.cm}],"
        f"down [{u.m / u.s**2}]\n" + data
    )
    with pytest.raises(ValueError):
        EvaluationResult.from_file(path, **CSV)


def test_gdf_without_gap_and_explicit_tolerance(tmp_path):
    path = tmp_path / "small.gdf"
    header = HEADER.replace("gapvalue 999.0000\n", "")
    path.write_text(header + DATA.replace("350.25 1.25", "350.25000000001 1.25"))
    result = EvaluationResult.from_file(path, **GDF)
    assert result.rows[0][0]["longitude"].m_as(u.deg) == 350.25000000001
    assert result.rows[1][1][0].m_as(u.m) == 999
    with pytest.raises(ValueError, match="support"):
        EvaluationResult.from_file(path, **(GDF | {"coordinate_tolerance": 0}))


def test_invalid_output_schema_preserves_destination(tmp_path):
    path = tmp_path / "result.gdf"
    path.write_text(HEADER + DATA)
    result = EvaluationResult.from_file(path, **GDF)
    with pytest.raises(ValueError):
        result.to_file(path, format="csv")
    assert path.read_text() == HEADER + DATA


def test_gdf_zero_tolerance_compares_decimal_grid_nodes(tmp_path):
    # A binary64 addition of 0.1 and 0.2 rounds above the middle node.
    header = (
        HEADER.replace("longlimit_west 350", "longlimit_west 0.1")
        .replace("longlimit_east 350.25", "longlimit_east 0.5")
        .replace("gridstep 0.25", "gridstep 0.2")
        .replace("latlimit_north 1.25", "latlimit_north 1.2")
        .replace("longitude_parallels 2", "longitude_parallels 3")
        .replace("number_of_gridpoints 4", "number_of_gridpoints 6")
    )
    path = tmp_path / "grid.gdf"
    rows = "".join(f"{lon} {lat} 5\n" for lat in (1, 1.2) for lon in (0.1, 0.3, 0.5))
    options = GDF | {"coordinate_tolerance": 0, "expected_rows": 6}
    path.write_text(header + rows)
    result = EvaluationResult.from_file(path, **options)
    assert result.to_file(path, format="gdf") == 6
    assert EvaluationResult.from_file(path, **options) == result


def test_gdf_literal_coordinate_outside_tolerance_before_rounding(tmp_path):
    path = tmp_path / "grid.gdf"
    path.write_text(HEADER + DATA.replace("350.25 1.25", "350.250000000000001 1.25"))
    with pytest.raises(ValueError, match="support"):
        EvaluationResult.from_file(path, **(GDF | {"coordinate_tolerance": 0}))


def test_gdf_coordinate_tolerance_cannot_pass_the_pole(tmp_path):
    path = tmp_path / "grid.gdf"
    header = HEADER.replace("north 1.25", "north 90").replace("south 1", "south 89.75")
    rows = "".join(
        f"{x} {y} 2\n" for y in ("90.00000000001", "89.75") for x in (350, 350.25)
    )
    path.write_text(header + rows)
    with pytest.raises(ValueError, match="support"):
        EvaluationResult.from_file(path, **GDF)
