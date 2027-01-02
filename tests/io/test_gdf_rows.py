"""Numeric GDF controls with explicit source order and exact decimal labels."""

from itertools import product

import pytest

from pygeoid.io._gdf_rows import _read_gdf_rows

HEADER = """Grid File
product_type gravity_field
modelname Synthetic
functional geoid
unit meter
long_lat_unit degree
latlimit_north -1
latlimit_south -1.25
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
OPTIONS = dict(
    fields=("longitude", "latitude", "geoid"),
    missing_token="999.0000",
    latitude_order="descending",
    longitude_order="ascending",
    traversal="latitude-major",
    coordinate_atol=0,
)
DATA = [
    "350 -1 0",
    "350.25 -1 999",
    "350.50 -1 -0.0",
    "350 -1.25 -2.5D-1",
    "350.25 -1.25 999.0000",
    "350.50 -1.25 999.00000000000000000000001",
]


def read(data=DATA, header=HEADER, **changes):
    return _read_gdf_rows(
        iter(header.splitlines(keepends=True) + [line + "\n" for line in data]),
        **(OPTIONS | changes),
    )


def test_units_missing_zero_and_exact_decimal_marker():
    header, rows = read()
    rows = list(rows)
    assert header.columns == OPTIONS["fields"]
    assert header.units == ("deg.", "deg.", "meter")
    assert header.registration is None
    assert [(r.ordinal, r.row, r.column) for r in rows] == [
        (k, k // 3, k % 3) for k in range(6)
    ]
    assert [(r.longitude, r.latitude) for r in rows] == [
        (350, -1),
        (350.25, -1),
        (350.50, -1),
        (350, -1.25),
        (350.25, -1.25),
        (350.50, -1.25),
    ]
    # Exact Decimal marker equality, not comparison after binary64 rounding.
    assert [r.missing for r in rows] == [False, True, False, False, True, False]
    assert [r.value for r in rows] == [0.0, None, -0.0, -0.25, None, 999.0]
    assert rows[2].value.hex() == "-0x0.0p+0"
    assert rows[-1].tokens[-1] == "999.00000000000000000000001"


@pytest.mark.parametrize(
    "lat_order,lon_order,traversal",
    list(
        product(
            ["ascending", "descending"],
            ["ascending", "descending"],
            ["latitude-major", "longitude-major"],
        )
    ),
)
def test_all_explicit_axis_orders(lat_order, lon_order, traversal):
    y = [-1.25, -1]
    x = [350, 350.25, 350.50]
    if lat_order == "descending":
        y.reverse()
    if lon_order == "descending":
        x.reverse()
    ij = list(product(range(2), range(3)))
    if traversal == "longitude-major":
        ij.sort(key=lambda key: (key[1], key[0]))
    data = [f"{x[j]} {y[i]} {i * 10 + j}" for i, j in ij]
    _, rows = read(
        data, latitude_order=lat_order, longitude_order=lon_order, traversal=traversal
    )
    assert [(r.row, r.column, r.longitude, r.latitude, r.value) for r in rows] == [
        (i, j, x[j], y[i], i * 10 + j) for i, j in ij
    ]


def test_streaming_and_count_validation_on_exhaustion():
    seen = []

    def stream():
        yield from HEADER.splitlines(keepends=True)
        for line in DATA:
            seen.append(line)
            yield line + "\n"

    _, rows = _read_gdf_rows(stream(), **OPTIONS)
    assert seen == []
    assert next(rows).value == 0.0
    assert seen == DATA[:1]
    assert len(list(rows)) == 5
    assert seen == DATA
    _, rows = read(DATA[:-1])
    assert len([next(rows) for _ in range(5)]) == 5
    with pytest.raises(ValueError, match="Incomplete"):
        next(rows)
    _, rows = read(DATA + ["350 -1 3"])
    assert len([next(rows) for _ in range(6)]) == 6
    with pytest.raises(ValueError, match="trailing"):
        next(rows)


@pytest.mark.parametrize(
    "bad",
    [
        "350 -1",
        "350 -1 1 2",
        "",
        "350 -1 1\n350 -1 2",
        "350 1 1",
        "-10 -1 1",
        "350.25 -1 1",
        "350 -1.25 1",
        "350 -1 NaN",
        "350 -1 inf",
        "350 -1 1e309",
        "350 -1 1e-400",
        "350 -1 1_000",
        "350 -1 9x",
        "999 -1 1",
    ],
)
def test_refuse_bad_rows(bad):
    _, rows = read([bad] + DATA[1:])
    with pytest.raises(ValueError, match="GDF data row 1"):
        next(rows)


@pytest.mark.parametrize(
    "change",
    [
        {"missing_token": None},
        {"missing_token": "999"},
        {"fields": ("latitude", "longitude", "geoid")},
        {"latitude_order": "unknown"},
        {"longitude_order": "unknown"},
        {"traversal": "unknown"},
        {"coordinate_atol": 0.125},
        {"coordinate_atol": -1},
    ],
)
def test_refuse_undeclared_options(change):
    with pytest.raises(ValueError):
        read(**change)


def test_poles_and_full_circle_labels_and_exact_bound():
    h = (
        HEADER.replace("latlimit_north -1", "latlimit_north 90")
        .replace("latlimit_south -1.25", "latlimit_south -90")
        .replace("longlimit_west 350", "longlimit_west -180")
        .replace("longlimit_east 350.50", "longlimit_east 180")
        .replace("gridstep 0.25", "gridstep 180")
    )
    data = [f"{x} {y} 0" for y in (90, -90) for x in (-180, 0, 180)]
    _, rows = read(data, h)
    assert [(r.longitude, r.latitude) for r in rows] == [
        (-180, 90),
        (0, 90),
        (180, 90),
        (-180, -90),
        (0, -90),
        (180, -90),
    ]
    # This literal latitude rounds onto 90 in binary64 but is beyond the pole.
    _, rows = read(["-180 90.00000000000000000001 0"] + data[1:], h)
    with pytest.raises(ValueError, match="geographic bounds"):
        next(rows)


def test_explicit_non_numeric_or_absent_gap_and_tolerance():
    no_gap = HEADER.replace("gapvalue 999.0000\n", "")
    _, rows = read(["350 -1 999"] + DATA[1:], no_gap, missing_token=None)
    assert next(rows).value == 999.0
    h = HEADER.replace("gapvalue 999.0000", "gapvalue NA")
    _, rows = read(["350 -1 NA"] + DATA[1:], h, missing_token="NA")
    assert next(rows).missing
    # Tolerance explicit and strictly below half step; accepted difference
    # is inside the literal domain, with no hemisphere/longitude wrapping.
    data = DATA.copy()
    data[1] = "350.2500000001 -1 999"
    _, rows = read(data, coordinate_atol="0.000000001")
    decoded = list(rows)
    assert decoded[1].longitude == 350.2500000001
    _, rows = read(data)
    with pytest.raises(ValueError, match="grid order"):
        list(rows)


def test_rounded_header_does_not_create_row_tolerance():
    rounded = HEADER.replace("longlimit_east 350.50", "longlimit_east 350.500000001")
    with pytest.raises(ValueError, match="coordinate tolerance"):
        read(header=rounded)
    _, rows = read(header=rounded, coordinate_atol="0.000000001")
    assert len(list(rows)) == 6
