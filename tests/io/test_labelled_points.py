"""Synthetic point block labels and physical source line numbers."""

from io import StringIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.referencing import Epoch

from pygeoid.io._labelled_points import _labelled_points
from pygeoid.io._point_input import _point_input


@pytest.fixture
def layout():
    return dict(
        roles=("longitude", "height", "latitude"),
        angle_unit=u.deg,
        height_unit=u.km,
        delimiter=",",
        longitude_bounds=(-180, 180),
        ellipsoid=Ellipsoid("S", "Earth", 6000 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        missing_height=None,
        max_rows=12,
        line_limit=100,
        block_size=2,
    )


@pytest.mark.parametrize("block_size", [1, 2, 3, 20])
def test_unicode_leading_zeroes_and_global_ids(layout, block_size):
    # Blank lines and identical geometry do not change literal station IDs
    # or one-based physical-line evaluation IDs.
    text = "001,0,0,0\r\n\r\n1,0,0,0\n\n\nÅ,0,1,0\n 東京 ,0,2,0\n"
    source = StringIO(text)
    blocks = list(
        _labelled_points(
            source, **(layout | dict(identifier=True, block_size=block_size))
        )
    )
    rows = tuple(row for batch, _ in blocks for row in batch)
    names = ("001", "1", "Å", "東京")
    assert tuple(row.identifier for row in rows) == names
    assert tuple(row.row for row in rows) == (1, 3, 6, 7)
    assert tuple(row.height for row in rows) == (0, 0, 1000, 2000)
    assert tuple(key for _, sites in blocks for key in sites.ids) == (
        "1",
        "3",
        "6",
        "7",
    )
    assert (
        tuple(point.id for _, sites in blocks for point in sites.points.values())
        == names
    )
    # Independent spherical relation at equator and zero longitude:
    # body-fixed (X,Y,Z) = (R + ellipsoidal height,0,0). Metre tolerance
    # covers floating-point trig/multiplication at a 6000 m scale.
    xyz = np.concatenate(
        [sites.xyz.nominal.m_as(u.m).reshape(-1, 3) for _, sites in blocks]
    )
    np.testing.assert_allclose(
        xyz,
        [[6000, 0, 0], [6000, 0, 0], [7000, 0, 0], [8000, 0, 0]],
        atol=1e-11,
        rtol=0,
    )
    assert all(
        point.position.frame == "F" and point.position.epoch == layout["epoch"]
        for _, sites in blocks
        for point in sites.points.values()
    )
    assert not source.closed


@pytest.mark.parametrize("delimiter", ["whitespace", ",", ";", "\t"])
def test_labelled_and_unlabelled_are_explicit(layout, delimiter):
    # Omitted height remains missing in row metadata, even though the
    # caller specified an effective evaluation height of 200 m.
    sep = " " if delimiter == "whitespace" else delimiter
    settings = layout | dict(
        roles=("latitude", "longitude"),
        delimiter=delimiter,
        missing_height=200 * u.m,
        block_size=1,
    )
    coords = [sep.join(("0", "0")), sep.join(("0", "0"))]
    for identifier in (False, True):
        names = ("000", "Μ") if identifier else (None, None)
        lines = [
            sep.join((name, coord)) if name is not None else coord
            for name, coord in zip(names, coords, strict=True)
        ]
        text = "\n\n".join(lines)
        source = StringIO(text)
        blocks = list(_labelled_points(source, **settings, identifier=identifier))
        assert [rows[0].identifier for rows, _ in blocks] == list(names)
        assert [rows[0].row for rows, _ in blocks] == [1, 3]
        assert [rows[0].height for rows, _ in blocks] == [None, None]
        assert [sites.ids for _, sites in blocks] == [("1",), ("3",)]
        assert [next(iter(sites.points.values())).id for _, sites in blocks] == (
            ["000", "Μ"] if identifier else ["1", "3"]
        )
        for _, sites in blocks:
            np.testing.assert_allclose(
                sites.xyz.nominal.m_as(u.m).reshape(-1, 3),
                [[6200, 0, 0]],
                atol=1e-11,
                rtol=0,
            )
        assert not source.closed


@pytest.mark.parametrize("block_size", [1, 2, 9])
@pytest.mark.parametrize("alias", ["001", " 001 ", "\u2003001\u2003"])
def test_duplicate_and_padded_alias_across_blocks(layout, block_size, alias):
    text = f"001,0,0,0\n\nB,0,0,0\n{alias},0,1,0\n"
    source = StringIO(text)
    with pytest.raises(ValueError, match=r"Duplicate identifier at line 4 .*line 1"):
        list(
            _labelled_points(
                source, **(layout | dict(block_size=block_size)), identifier=True
            )
        )
    assert not source.closed


def test_late_duplicate_preserves_earlier_yield(layout):
    source = StringIO("A,0,0,0\n\n A ,0,0,0\n")
    blocks = _labelled_points(source, **layout, identifier=True)
    rows, sites = next(blocks)
    assert rows[0].identifier == "A" and sites.ids == ("1",)
    with pytest.raises(ValueError, match="line 3"):
        next(blocks)
    assert not source.closed


def test_unicode_spelling_is_not_normalised(layout):
    # Exact identifier equality only; composed/decomposed forms are kept
    # distinct, as are case and leading zeroes.
    labels = ("É", "E\u0301", "é", "01", "1")
    text = "".join(f"{label},0,0,0\n" for label in labels)
    blocks = list(_labelled_points(StringIO(text), **layout, identifier=True))
    assert tuple(row.identifier for rows, _ in blocks for row in rows) == labels


def test_ordered_declarations_and_radian_conversion_match_existing_reader(layout):
    text = "A,0,0.5,0\n\nB,0,0.5,0\n"
    settings = layout | dict(angle_unit=u.rad, delimiter=",", block_size=1)
    baseline = _point_input(
        StringIO(text),
        **{k: v for k, v in settings.items() if k != "block_size" and k != "roles"},
        roles=("id", *settings["roles"]),
        duplicate_ids="reject",
    )
    blocks = list(
        _labelled_points(
            StringIO(text),
            **(
                settings
                | dict(
                    roles=iter(settings["roles"]),
                    longitude_bounds=iter(settings["longitude_bounds"]),
                )
            ),
            identifier=True,
        )
    )
    rows = tuple(row for rows, _ in blocks for row in rows)
    assert rows == baseline[0]
    assert [row.height for row in rows] == [500, 500]
    assert tuple(key for _, sites in blocks for key in sites.ids) == baseline[1].ids


@pytest.mark.parametrize(
    "text,match",
    [
        ("A,0,0,0\n\nB,0,0,91\n", "line 3"),
        ("A,0,0,0\n\nB,0,0\n", "line 3"),
        ("A,0,0,0\n\n,0,0,0\n", "line 3"),
        ("A,0,0,0\n\nB C,0,0,0\n", "line 3"),
        ("A,0,0,0\n\nB,180.000000000000001,0,0\n", "line 3"),
    ],
)
def test_invalid_later_block_has_physical_line(layout, text, match):
    with pytest.raises(ValueError, match=match):
        list(_labelled_points(StringIO(text), **layout, identifier=True))


@pytest.mark.parametrize(
    "changes",
    [
        dict(block_size=0),
        dict(block_size=True),
        dict(max_rows=0),
        dict(line_limit=0),
        dict(identifier="yes"),
        dict(roles=("id", "longitude", "latitude")),
        dict(roles={"longitude", "latitude"}),
        dict(longitude_bounds={-180, 180}),
    ],
)
def test_invalid_layout_and_budget(layout, changes):
    with pytest.raises(ValueError):
        list(
            _labelled_points(
                StringIO("A,0,0,0\n"), **(layout | dict(identifier=True) | changes)
            )
        )


def test_global_budget_and_blank_lines(layout):
    text = "A,0,0,0\n\nB,0,0,0"
    source = StringIO(text)
    with pytest.raises(ValueError, match="line 3"):
        list(_labelled_points(source, **(layout | dict(max_rows=2)), identifier=True))
    assert not source.closed
    with pytest.raises(ValueError, match="line 1"):
        list(
            _labelled_points(
                StringIO(text), **(layout | dict(line_limit=7)), identifier=True
            )
        )
    result = list(
        _labelled_points(
            StringIO(text), **(layout | dict(max_rows=3, line_limit=8)), identifier=True
        )
    )
    assert [rows[0].row for rows, _ in result] == [1, 3]
    with pytest.raises(ValueError, match="decoded point rows"):
        list(_labelled_points(StringIO("\n\n"), **layout))


def test_blank_block_cannot_distort_source_line_numbers(layout):
    with pytest.raises(ValueError, match="line 2"):
        list(
            _labelled_points(
                ["A,0,0,0\n", "\n\n", "B,0,0,0\n"],
                **(layout | dict(identifier=True, block_size=1)),
            )
        )
