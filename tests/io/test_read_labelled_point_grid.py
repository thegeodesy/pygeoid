from io import StringIO

import pytest
from thegeodesy import u

from pygeoid.io._field_exchange import _field_exchange, _read_field_exchange


@pytest.fixture
def schema():
    return dict(
        coordinates={"latitude": u.deg, "longitude": u.deg, "height": u.m},
        quantities={"N": u.cm, "g": u.m / u.s**2},
        missing="NA",
        expected_rows=3,
    )


def header(schema):
    return (
        "id,"
        + ",".join(
            f"{k} [{v}]"
            for k, v in (*schema["coordinates"].items(), *schema["quantities"].items())
        )
        + "\n"
    )


def test_independent_point_fixture(schema):
    text = (
        "id,latitude [degree],longitude [degree],height [meter],N [centimeter],"
        "g [meter / second ** 2]\n"
        '001,45,-180,+1.25e2,0,-9.8\n"grid,2",45,-180,NA,NA,0\n003,-90,180,-0.0,NA,NA\n'
    )
    a, b, c = _read_field_exchange(StringIO(text), **schema)
    assert [row[0]["ids"] for row in (a, b, c)] == ["001", "grid,2", "003"]
    assert a[0]["latitude"].m_as(u.deg) == 45
    assert a[0]["longitude"].m_as(u.deg) == -180
    assert a[0]["height"].m_as(u.m) == 125
    assert a[1][0].m_as(u.cm) == 0
    assert a[1][1].m_as(u.m / u.s**2) == -9.8
    assert b[0]["height"] is None and b[1][0] is None
    assert b[1][1].m_as(u.m / u.s**2) == 0
    assert c[1] == (None, None)
    assert [row[0]["missing"] for row in (a, b, c)] == [False, False, True]


def test_writer_round_trip(schema):
    node = dict(latitude=1 * u.deg, longitude=2 * u.deg, height=0.1 * u.km)
    rows = [
        (node | {"ids": "001", "missing": False}, (0.1 * u.m, -9.8 * u.m / u.s**2)),
        (
            node | {"ids": 'grid, "two"\nline', "missing": False},
            (None, 0 * u.m / u.s**2),
        ),
        (node | {"ids": "003", "missing": True}, (1 * u.m, 8 * u.m / u.s**2)),
    ]
    output = StringIO()
    assert _field_exchange(output, [rows[:1], rows[1:]], **schema) == 3
    recovered = _read_field_exchange(StringIO(output.getvalue()), **schema)
    assert recovered[0][0]["height"].m_as(u.m) == 100
    assert recovered[0][1][0].m_as(u.cm) == 10
    assert recovered[1][0]["ids"] == rows[1][0]["ids"]
    assert recovered[1][1][0] is None
    assert recovered[2][1] == (None, None)
    again = StringIO()
    _field_exchange(again, [recovered], **schema)
    assert again.getvalue() == output.getvalue()


@pytest.mark.parametrize(
    "token", ["nan", "inf", "1_000", "1e999", "1e-999", "1.2.3", "", " 4"]
)
def test_invalid_numeric(schema, token):
    text = header(schema) + f"a,0,0,0,{token},0\n"
    with pytest.raises(ValueError, match="exchange value at line 2"):
        _read_field_exchange(StringIO(text), **(schema | {"expected_rows": 1}))


def test_counts_schema_and_budget(schema):
    h = header(schema)
    row = "a,0,0,0,0,0\n"
    for text in (h + row, h + row * 3, h + row + "b,0,0,0,0\n"):
        with pytest.raises(ValueError):
            _read_field_exchange(StringIO(text), **schema)
    for change in (
        {"coordinates": {"longitude": u.deg, "latitude": u.deg, "height": u.m}},
        {"quantities": {"N": u.m, "g": u.m / u.s**2}},
        {"missing": "0"},
        {"expected_rows": 0},
    ):
        with pytest.raises(ValueError):
            _read_field_exchange(StringIO(h + row), **(schema | change))
    assert _read_field_exchange(StringIO(h), **(schema | {"expected_rows": 0})) == ()
    with pytest.raises(ValueError, match="record budget"):
        _read_field_exchange(
            StringIO(h + '"' + "x\n" * 100 + '",0,0,0,0,0\n'),
            **(schema | {"expected_rows": 1, "line_limit": 100}),
        )
    with pytest.raises(ValueError, match="CSV"):
        _read_field_exchange(StringIO(h + '"unterminated'), **schema)
    with pytest.raises(ValueError, match="expected row count"):
        _read_field_exchange(
            StringIO(h + row + "b,0,0,0,0,0\n"), **(schema | {"expected_rows": 1})
        )


def test_missing_identity(schema):
    with pytest.raises(ValueError, match="ID"):
        _read_field_exchange(
            StringIO(header(schema) + ",0,0,0,0,0\n"), **(schema | {"expected_rows": 1})
        )
