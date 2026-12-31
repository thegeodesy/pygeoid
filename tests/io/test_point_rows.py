import itertools

import pytest

from pygeoid.io._point_rows import _decode_point_rows

OPTS = dict(
    identifier=True,
    axis_order="lat-lon",
    height=True,
    delimiter=",",
    longitude_bounds=(-180, 180),
    duplicate_ids="reject",
)


@pytest.mark.parametrize(
    "ident,axes,h",
    list(itertools.product((False, True), ("lat-lon", "lon-lat"), (False, True))),
)
def test_layouts(ident, axes, h):
    coords = ["90", "-180"] if axes == "lat-lon" else ["-180", "90"]
    rows = [
        ",".join((["001"] if ident else []) + coords + (["-5"] if h else [])),
        ",".join((["002"] if ident else []) + coords + (["0"] if h else [])),
    ]
    r = _decode_point_rows(
        rows, **(OPTS | dict(identifier=ident, axis_order=axes, height=h))
    )
    assert [x.row for x in r] == [1, 2]
    assert [x.identifier for x in r] == (["001", "002"] if ident else [None, None])
    assert [(x.latitude, x.longitude) for x in r] == [(90, -180)] * 2
    assert [x.height for x in r] == ([-5, 0] if h else [None, None])


@pytest.mark.parametrize(
    "row",
    [
        "001,91,0,0",
        "002,0,181,0",
        "003,0,0,nan",
        "004,0,,0",
        "a;z,0,0,0",
        "005,0,0",
        "006,0,0,0,1",
        "007,0,0,inf",
    ],
)
def test_invalid(row):
    with pytest.raises(ValueError, match="row 2"):
        _decode_point_rows(["000,0,0,0", row], **OPTS)


def test_duplicate_and_delimiters():
    lines = ["001,0,0,0", "001,0,0,0"]
    with pytest.raises(ValueError, match="row 2.*Duplicate"):
        _decode_point_rows(lines, **OPTS)
    assert len(_decode_point_rows(lines, **(OPTS | dict(duplicate_ids="allow")))) == 2
    for delim, row in [
        ("whitespace", "004 -90 180 -1"),
        ("\t", "004\t-90\t180\t-1"),
        (";", "004;-90;180;-1"),
    ]:
        r = _decode_point_rows([row], **(OPTS | dict(delimiter=delim)))
        assert r[0].identifier == "004" and r[0].height == -1


@pytest.mark.parametrize(
    "row",
    ["01,90.000000000000001,0,1", "01,0,-180.000000000000001,0", "01,0,0,-1e-999"],
)
def test_decimal_limits_before_rounding(row):
    with pytest.raises(ValueError, match="row 1"):
        _decode_point_rows([row], **OPTS)
