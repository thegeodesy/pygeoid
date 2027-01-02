"""Independent ICGEM error-layout loss fixtures."""

from hashlib import sha256
from itertools import product
from zipfile import ZipFile

import pytest

from pygeoid.io._error_conversion import (
    _classify_error_conversion,
    _indexed_error_conversion,
)
from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_output import _encode_temporal_gfc

LAYOUTS = {
    "no": (),
    "formal": ("formal",),
    "calibrated": ("calibrated",),
    "calibrated_and_formal": ("calibrated", "formal"),
}
VALUES = {
    "calibrated": ("-0D+0", "2.3D-1000"),
    "formal": ("3.25", "0"),
}
LIMITS = dict(
    source_limit=10000, content_limit=10000, line_limit=1000, index_limit=1000
)


@pytest.mark.parametrize("source,target", tuple(product(LAYOUTS, repeat=2)))
def test_independent_layout_matrix(source, target):
    evidence = {family: VALUES[family] for family in LAYOUTS[source]}
    report = _classify_error_conversion(
        [(17, evidence)], source_layout=source, target_layout=target
    )
    expected_drops = [
        (family, channel, value)
        for family in ("calibrated", "formal")
        if family in LAYOUTS[source] and family not in LAYOUTS[target]
        for channel, value in zip(("C", "S"), VALUES[family], strict=True)
    ]
    expected_missing = [
        (family, channel)
        for family in ("calibrated", "formal")
        if family not in LAYOUTS[source] and family in LAYOUTS[target]
        for channel in ("C", "S")
    ]
    assert [(e.family, e.component, e.token) for e in report.dropped] == expected_drops
    assert [(e.family, e.component) for e in report.unavailable] == expected_missing
    assert report.representable == (not expected_missing)
    assert report.omitted_families == tuple(
        name for name in LAYOUTS[source] if name not in LAYOUTS[target]
    )
    assert report.unsupported_families == tuple(
        name for name in LAYOUTS[target] if name not in LAYOUTS[source]
    )
    assert len(report.entries) == 4
    for e in report.entries:
        assert e.row == 17
        if e.family not in LAYOUTS[source]:
            assert e.source_state == "absent" and e.token is None
        else:
            i = ("C", "S").index(e.component)
            assert e.token == VALUES[e.family][i]
            assert e.source_state == (
                "zero"
                if (e.family, e.component) in (("calibrated", "C"), ("formal", "S"))
                else "present"
            )
        if e.family not in LAYOUTS[target]:
            assert e.target_state == "absent"
        elif e.family not in LAYOUTS[source]:
            assert e.target_state == "unavailable" and e.action == "unavailable"
        else:
            assert e.target_state == e.source_state and e.action == "retain"


def test_unavailable_declared_evidence_and_empty_support():
    rows = [(3, {"formal": ("0", None)}), (9, {}), (11, {"formal": ("4", "5")})]
    report = _classify_error_conversion(
        rows, source_layout="formal", target_layout="formal"
    )
    assert [(e.row, e.component, e.source_state) for e in report.unavailable] == [
        (3, "S", "unavailable"),
        (9, "C", "unavailable"),
        (9, "S", "unavailable"),
    ]
    assert not report.representable
    assert not report.dropped
    assert [e.token for e in report.entries if e.action == "retain"] == ["0", "4", "5"]
    omitted = _classify_error_conversion(
        rows, source_layout="formal", target_layout="no"
    )
    # Unavailable entries are not treated as observed or synthesised zeros.
    assert [(e.row, e.component, e.token) for e in omitted.dropped] == [
        (3, "C", "0"),
        (11, "C", "4"),
        (11, "S", "5"),
    ]
    assert omitted.representable
    declaration = _classify_error_conversion(
        [], source_layout="no", target_layout="formal"
    )
    assert not declaration.representable and declaration.unsupported_families == (
        "formal",
    )
    assert not declaration.entries and not declaration.unavailable


@pytest.mark.parametrize(
    "rows",
    [
        [(1, {"calibrated": ("1", "2")})],
        [(1, {"formal": ("1",)})],
        [(1, {"formal": "12"})],
        [(1, {"formal": (1, "2")})],
        [(1, {"formal": ("-1e-1000", "0")})],
        [(1, {"formal": ("nan", "2")})],
        [(1, {"formal": ("1e100001", "2")})],
        [(1, {}), (1, {})],
        [([], {})],
    ],
)
def test_invalid_evidence(rows):
    with pytest.raises(ValueError):
        _classify_error_conversion(rows, source_layout="formal", target_layout="no")


@pytest.mark.parametrize(
    "source,target", [("none", "no"), ("no", "both"), ([], "formal")]
)
def test_invalid_layout(source, target):
    with pytest.raises(ValueError, match="layout"):
        _classify_error_conversion([], source_layout=source, target_layout=target)


def header(version):
    return dict(
        modelname="Synthetic",
        product_type="gravity_field",
        earth_gravity_constant="4",
        radius="2",
        max_degree="2",
        errors="calibrated_and_formal",
        format=version,
    )


@pytest.mark.parametrize("version", ["icgem1.0", "icgem2.0"])
def test_indexed_temporal_identity_and_replay(tmp_path, version):
    # Deliberately put an amplitude before its base and include inactive
    # zonal S sigmas. The grouped reader must not reorder the report.
    base_tail = (
        ["20240101"] if version == "icgem1.0" else ["20240101.0000", "20240201.0000"]
    )
    rate_tail = [] if version == "icgem1.0" else base_tail
    period_tail = ["1.0"] if version == "icgem1.0" else [*base_tail, "1.0"]
    rows = [
        ["asin", "1", "1", "2", "3", "1", "2", "3", "4", *period_tail],
        ["gfc", "0", "0", "1", "0", "-0", "7", "0", "8"],
        ["gfct", "1", "1", "5", "6", "0", "0", "2", "3", *base_tail],
        ["trnd", "1", "1", "7", "8", "5", "6", "7", "8", *rate_tail],
    ]
    source = tmp_path / "original.gfc"
    with source.open("wb") as stream:
        _encode_temporal_gfc(header(version), rows, stream)
    before = source.read_bytes()
    with _record_index(source, **LIMITS) as index:
        result = _indexed_error_conversion(index, target_layout="formal")
    assert result.source_digest == sha256(before).hexdigest()
    assert result.content_digest == result.source_digest and result.member is None
    entries = result.comparison.entries
    identities = [entries[i].row for i in range(0, len(entries), 4)]
    assert [(r.keyword, r.degree, r.order, r.tail) for r in identities] == [
        ("asin", 1, 1, tuple(period_tail)),
        ("gfc", 0, 0, ()),
        ("gfct", 1, 1, tuple(base_tail)),
        ("trnd", 1, 1, tuple(rate_tail)),
    ]
    assert [r.ordinal for r in identities] == list(range(8, 12))
    assert [
        (e.row.keyword, e.component, e.token) for e in result.comparison.dropped
    ] == [
        (row[0], channel, token)
        for row in rows
        for channel, token in zip(("C", "S"), row[5:7], strict=True)
    ]
    # Independently construct the requested layout and use the existing
    # reader again; all retained formal lexemes and temporal tails agree.
    output = tmp_path / "formal.gfc"
    with output.open("wb") as stream:
        _encode_temporal_gfc(
            header(version) | {"errors": "formal"},
            [row[:5] + row[7:] for row in rows],
            stream,
        )
    with _record_index(output, **LIMITS) as index:
        restored = _indexed_error_conversion(index, target_layout="formal")
        impossible = _indexed_error_conversion(
            index, target_layout="calibrated_and_formal"
        )
    retained = [
        (e.row, e.family, e.component, e.token) for e in entries if e.action == "retain"
    ]
    assert retained == [
        (e.row, e.family, e.component, e.token)
        for e in restored.comparison.entries
        if e.action == "retain"
    ]
    assert not impossible.comparison.representable
    assert len(impossible.comparison.unavailable) == 8
    assert source.read_bytes() == before


def test_indexed_short_and_non_gravity_records(tmp_path):
    path = tmp_path / "bad.gfc"
    for text in (
        "errors formal\nmax_degree 0\nend_of_head\ngfc 0 0 1 0 2\n",
        "product_type ocean_tides\nerrors formal\nmax_degree 0\nend_of_head\n",
    ):
        path.write_text(text)
        with _record_index(path, **LIMITS) as index, pytest.raises(ValueError):
            _indexed_error_conversion(index, target_layout="no")


def test_indexed_static_zip_and_legacy_dot(tmp_path):
    static = b"errors calibrated\nmax_degree 2\nend_of_head\ngfc 2 0 1 0 0 2D-3\n"
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("nested/static.gfc", static)
    before = path.read_bytes()
    with _record_index(path, member="nested/static.gfc", **LIMITS) as index:
        result = _indexed_error_conversion(index, target_layout="no")
    assert result.source_digest == sha256(before).hexdigest()
    assert result.content_digest == sha256(static).hexdigest()
    assert result.member == "nested/static.gfc"
    assert [
        (e.row.ordinal, e.component, e.token) for e in result.comparison.dropped
    ] == [(3, "C", "0"), (3, "S", "2D-3")]
    assert path.read_bytes() == before

    path = tmp_path / "legacy.gfc"
    path.write_text(
        "errors formal\nmax_degree 1\nend_of_head\n"
        "dot 1 1 3 4 0 1\ngfct 1 1 5 6 2 0 20240201\n"
    )
    with _record_index(path, **LIMITS) as index:
        result = _indexed_error_conversion(index, target_layout="no")
    assert [(e.row.keyword, e.row.tail) for e in result.comparison.dropped] == [
        ("dot", ()),
        ("dot", ()),
        ("gfct", ("20240201",)),
        ("gfct", ("20240201",)),
    ]
