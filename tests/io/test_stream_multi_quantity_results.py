import csv
from io import StringIO

import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.io._point_results import _stream_point_results
from pygeoid.io._point_rows import _decode_point_rows
from pygeoid.io._point_sites import _point_sites


@pytest.fixture
def case():
    rows = _decode_point_rows(
        ["001 0 180", "001 -90 -180", "02 10 20"],
        identifier=True,
        axis_order="lat-lon",
        height=False,
        delimiter="whitespace",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
    )
    rows, sites = _point_sites(
        rows,
        ellipsoid=Ellipsoid("S", "Earth", 6e6 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=1 * u.m,
    )
    values = {
        "potential": ObservationVector(
            ("3", "1", "2"), Quantity.exact([1, 0, 3] * u.m**2 / u.s**2)
        ),
        "north": ObservationVector(
            ("2", "3", "1"),
            Quantity.exact([-1, 2, -3] * u.m / u.s**2),
            (True, False, False),
        ),
        "down": ObservationVector(
            ("1", "2", "3"),
            Quantity.exact([0, -4, 1] * u.m / u.s**2),
            (False, False, True),
        ),
    }
    kwargs = dict(
        units={
            "potential": u.m**2 / u.s**2,
            "north": u.cm / u.s**2,
            "down": u.cm / u.s**2,
        },
        coordinates={"latitude": u.deg, "longitude": u.deg, "height": u.cm},
        missing="NA",
        mask_reasons={"north": {"2": "pole convention"}, "down": {"3": "not supplied"}},
    )
    return rows, sites, values, kwargs


def test_stream(case):
    rows, sites, values, kwargs = case
    out = StringIO()
    count, meta = _stream_point_results(out, rows, sites, values, **kwargs)
    assert count == 3
    table = list(csv.reader(StringIO(out.getvalue())))
    assert table[1:] == [
        ["1", "0.0", "180.0", "NA", "0.0", "-300.0", "0.0"],
        ["2", "-90.0", "-180.0", "NA", "3.0", "NA", "-400.0"],
        ["3", "10.0", "20.0", "NA", "1.0", "200.0", "NA"],
    ]
    assert meta == (
        (rows[0], "1", {}),
        (rows[1], "2", {"north": "pole convention"}),
        (rows[2], "3", {"down": "not supplied"}),
    )
    assert [row.identifier for row, _, _ in meta] == ["001", "001", "02"]


def test_preflight(case):
    rows, sites, values, kwargs = case
    for v, kw in [
        (
            values
            | {
                "north": ObservationVector(
                    ("1", "2"), Quantity.exact([1, 2] * u.m / u.s**2)
                )
            },
            kwargs,
        ),
        (
            values
            | {
                "north": ObservationVector(
                    ("1", "2", "4"), Quantity.exact([1, 2, 3] * u.m / u.s**2)
                )
            },
            kwargs,
        ),
        (values, kwargs | {"units": kwargs["units"] | {"down": u.s}}),
        (values, kwargs | {"coordinates": {"height": u.s}}),
        (values, kwargs | {"mask_reasons": {}}),
        (
            values,
            kwargs
            | {
                "mask_reasons": kwargs["mask_reasons"] | {"potential": {"1": "surplus"}}
            },
        ),
    ]:
        out = StringIO()
        with pytest.raises((ValueError, TypeError)):
            _stream_point_results(out, rows, sites, v, **kw)
        assert out.getvalue() == ""
    out = StringIO()
    with pytest.raises(ValueError):
        _stream_point_results(out, (rows[0], rows[0], rows[2]), sites, values, **kwargs)
    assert out.getvalue() == ""
    with pytest.raises(ValueError):
        ObservationVector(("1", "1", "2"), Quantity.exact([1, 2, 3] * u.m))
