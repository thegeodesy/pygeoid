"""Exact input identity and boolean exclusion mask controls."""

from io import StringIO

import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.referencing import Epoch

from pygeoid.io._point_exclusions import _point_exclusions
from pygeoid.io._point_layout import PointTable


@pytest.fixture
def table():
    # Repeated station names and a skipped physical source line must not
    # change the identities used to align flags.
    return PointTable.from_stream(
        StringIO("A 0 0 0\n\nA 1 2 0\nB 3 4 0\n"),
        roles=("id", "latitude", "longitude", "height"),
        angle_unit=u.deg,
        height_unit=u.m,
        delimiter="whitespace",
        longitude_bounds=(-180, 180),
        duplicate_ids="allow",
        ellipsoid=Ellipsoid("S", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=None,
        max_rows=4,
        line_limit=100,
    )


def test_permutation_and_all_excluded(table):
    assert table.sites.ids == ("1", "3", "4")
    assert [r.identifier for r in table.rows] == ["A", "A", "B"]
    ids = table.sites.ids
    assert _point_exclusions(StringIO("4 true\n1 false\n3 false\n"), ids=ids) == (
        False,
        False,
        True,
    )
    assert _point_exclusions(StringIO("3 false\n4 true\n1 false\n"), ids=ids) == (
        False,
        False,
        True,
    )
    flags = _point_exclusions(StringIO("4 true\n3 true\n1 true\n"), ids=ids)
    assert flags == (True, True, True) and all(type(x) is bool for x in flags)
    assert _point_exclusions(StringIO("4 false\n1 false\n3 false\n"), ids=ids) == (
        False,
        False,
        False,
    )
    assert _point_exclusions(StringIO("001 true"), ids=("001",)) == (True,)


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "whitespace"])
def test_declared_delimiters(delimiter):
    sep = "  " if delimiter == "whitespace" else delimiter
    assert _point_exclusions(
        StringIO(f"B{sep}false\r\nA{sep}true"), ids=("A", "B"), delimiter=delimiter
    ) == (True, False)


@pytest.mark.parametrize(
    "text, message",
    [
        ("1 true\n1 false\n", "Duplicate"),
        ("1 true\n4 false\n", "Unmatched"),
        ("1 true\n", "Missing"),
        ("", "Missing"),
        ("001 true\n3 false\n", "Unmatched"),
        ("A true\n3 false\n", "Unmatched"),
        ("1 1\n3 false\n", "Non-boolean"),
        ("1 0\n3 false\n", "Non-boolean"),
        ("1 yes\n3 false\n", "Non-boolean"),
        ("1 True\n3 false\n", "Non-boolean"),
        ("1 false # note\n3 true\n", "field count"),
        ("1\n3 false\n", "field count"),
        ("1 true\n\n", "field count"),
        ("1 true\n3 false\n4 true\n", "budget"),
    ],
)
def test_strict_rows(text, message):
    with pytest.raises(ValueError, match=message):
        _point_exclusions(StringIO(text), ids=("1", "3"))


def test_invalid_order_and_limits():
    for ids in ((), ("A", "A"), (" A",), (1,)):
        with pytest.raises(ValueError):
            _point_exclusions([], ids=ids)
    for ids in ("A", {"A"}, {"A": True}):
        with pytest.raises(TypeError):
            _point_exclusions([], ids=ids)
    for options in ({"max_rows": True}, {"line_limit": 0}, {"delimiter": "|"}):
        with pytest.raises(ValueError):
            _point_exclusions([], ids=("A",), **options)
    with pytest.raises(ValueError, match="budget"):
        _point_exclusions(StringIO("A false"), ids=("A",), line_limit=6)
    with pytest.raises(TypeError):
        _point_exclusions([b"A true"], ids=("A",))
    with pytest.raises(TypeError):
        _point_exclusions("A true", ids=("A",))

    with pytest.raises(ValueError, match="physical exclusion row"):
        _point_exclusions(["A\ntrue"], ids=("A",))
