from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_parameters import _ParameterKey, _temporal_parameters

_LIMITS = dict(
    source_limit=10000, content_limit=10000, line_limit=200, index_limit=1000
)


def _read(path, **kwargs):
    with _record_index(path, **_LIMITS) as index:
        return _temporal_parameters(index, **kwargs)


def test_segmented_identities_and_permutation(tmp_path):
    header = (
        "format icgem2.0\nerrors calibrated_and_formal\nmax_degree 2\nend_of_head\n"
    )
    a, b, c = ("20240101.0000", "20240201.0000", "20240301.0000")
    rows = [
        "gfc 0 0 1 0 0 0 1e-3 0",
        f"gfct 2 1 2 3 0 4 5 0 {a} {b}",
        f"gfct 2 1 6 7 8 0 0 9 {b} {c}",
        f"trnd 2 1 10 11 0 12 13 14 {a} {b}",
        f"asin 2 1 15 16 17 18 0 20 {a} {b} 1",
        f"asin 2 1 21 22 0 24 25 26 {a} {b} 0.5",
        f"acos 2 1 27 28 29 30 31 0 {a} {b} 1.0",
        f"asin 2 1 32 33 34 35 36 37 {b} {c} 1D0",
    ]
    path = tmp_path / "source.gfc"
    path.write_text(header + "\n".join(rows) + "\n")
    first = _read(path, source="edition")
    assert (
        first.source_digest
        == first.content_digest
        == sha256(path.read_bytes()).hexdigest()
    )
    assert first.independent is None
    assert len(first.parameters) == 16
    # Independent hand-assembled identities and channel/error selections.
    expected = {
        _ParameterKey("edition", None, None, 0, 0, "gfc", "C", None, None): (
            1,
            0,
            0.001,
        ),
        _ParameterKey("edition", None, (a, b), 2, 1, "gfct", "S", None, a): (3, 4, 0),
        _ParameterKey("edition", None, (b, c), 2, 1, "gfct", "S", None, b): (7, 0, 9),
        _ParameterKey("edition", None, (a, b), 2, 1, "trnd", "C", None, a): (10, 0, 13),
        _ParameterKey("edition", None, (a, b), 2, 1, "asin", "C", 1.0, a): (15, 17, 0),
        _ParameterKey("edition", None, (a, b), 2, 1, "asin", "C", 0.5, a): (21, 0, 25),
        _ParameterKey("edition", None, (a, b), 2, 1, "acos", "S", 1.0, a): (28, 30, 0),
        _ParameterKey("edition", None, (b, c), 2, 1, "asin", "C", 1.0, b): (32, 34, 36),
    }
    for key, values in expected.items():
        assert first.parameters[key][:3] == values
    assert not any(key.degree == 1 for key in first.parameters)
    path.write_text(header + "\n".join(reversed(rows)) + "\n")
    second = _read(path, source="edition", independent=True)
    assert second.independent is True
    assert first.source_digest != second.source_digest
    assert first.parameters.keys() == second.parameters.keys()
    for key, record in first.parameters.items():
        assert record[:3] == second.parameters[key][:3]
        assert record.ordinal + second.parameters[key].ordinal == 15
    # Default keys bind the actual byte source; distinct editions never alias.
    assert first.parameters.keys().isdisjoint(_read(path).parameters)
    assert first.parameters.keys().isdisjoint(_read(path, source="another").parameters)


@pytest.mark.parametrize(
    "layout,fields,errors",
    [
        ("no", "", (None, None)),
        ("formal", " 0 2", (None, 0)),
        ("calibrated", " 0 2", (0, None)),
        ("calibrated_and_formal", " 0 2 3 4", (0, 3)),
    ],
)
def test_legacy_origin_and_uncertainty_availability(tmp_path, layout, fields, errors):
    path = tmp_path / "legacy.gfc"
    path.write_text(
        f"errors {layout}\nmax_degree 1\nend_of_head\n"
        f"dot 1 0 0 0{fields}\n"
        f"gfct 1 0 1 0{fields} 20240229\n"
    )
    result = _read(path, independent=False)
    key = _ParameterKey(
        result.source_digest, None, None, 1, 0, "trnd", "C", None, "20240229"
    )
    assert result.independent is False
    assert result.parameters[key][:3] == (0, *errors)
    assert result.parameters[key._replace(channel="S")].value == 0
    assert result.parameters[key._replace(term="gfct")].value == 1


def test_archive_member_provenance_and_gap(tmp_path):
    content = (
        b"format icgem2.0\nerrors no\nmax_degree 1\nend_of_head\n"
        b"gfct 1 0 1 0 20240101.0000 20240201.0000\n"
        b"gfct 1 0 2 0 20240301.0000 20240401.0000\n"
    )
    path = tmp_path / "archive.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("a.gfc", content)
        archive.writestr("b.gfc", content)
    inventories = []
    for member in ("a.gfc", "b.gfc"):
        with _record_index(path, member=member, **_LIMITS) as index:
            inventories.append(_temporal_parameters(index, source="edition"))
    first, second = inventories
    assert first.content_digest == second.content_digest == sha256(content).hexdigest()
    assert (
        first.source_digest
        == second.source_digest
        == sha256(path.read_bytes()).hexdigest()
    )
    assert first.parameters.keys().isdisjoint(second.parameters)
    assert {key.window for key in first.parameters} == {
        ("20240101.0000", "20240201.0000"),
        ("20240301.0000", "20240401.0000"),
    }


@pytest.mark.parametrize(
    "extra",
    [
        "asin 1 1 1 0 20240101.0000 20240201.0000 1D0",
        "gfct 1 1 1 0 20240115.0000 20240301.0000",
        "asin 1 1 1 0 20240201.0000 20240301.0000 1",
    ],
)
def test_invalid_repeated_overlapping_or_orphan_term(tmp_path, extra):
    path = tmp_path / "bad.gfc"
    path.write_text(
        "format icgem2.0\nerrors no\nmax_degree 1\nend_of_head\n"
        "gfct 1 1 1 0 20240101.0000 20240201.0000\n"
        "asin 1 1 1 0 20240101.0000 20240201.0000 1.0\n" + extra + "\n"
    )
    with pytest.raises(ValueError):
        _read(path)
