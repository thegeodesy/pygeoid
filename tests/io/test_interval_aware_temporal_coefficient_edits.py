from datetime import datetime, timedelta
from hashlib import sha256
from math import pi, sin
from zipfile import ZipFile

import pytest

from pygeoid.io._record_index import _edited_records, _record_index
from pygeoid.io._temporal_edits import _plan_temporal_edit
from pygeoid.io._temporal_output import _encode_temporal_gfc
from pygeoid.io._temporal_roundtrip import _snapshot, _temporal_roundtrip
from pygeoid.io._temporal_source import _temporal_source

HEADER = dict(
    modelname="Synthetic",
    product_type="gravity_field",
    earth_gravity_constant="4",
    radius="2",
    max_degree="1",
    errors="calibrated_and_formal",
    format="icgem2.0",
)
A, B, C = "20200101.0000", "20200701.0000", "20210101.0000"
ROWS = [
    f"gfct 1 1 2 -1 1 2 3 4 {A} {B}",
    f"asin 1 1 3 -2 1 2 3 4 {A} {B} 1.0",
    f"acos 1 1 1 0 1 2 3 4 {A} {B} 2",
    f"gfct 1 1 8 1 5 6 7 8 {B} {C}",
    f"asin 1 1 3 -2 1 2 3 4 {B} {C} 1.0",
]
LIMITS = dict(
    source_limit=20000, content_limit=20000, line_limit=2000, index_limit=2000
)
CONVENTION = "gregorian-julian-year"


def _source(rows):
    return "\r\n".join(
        ["comment", "begin_of_head"]
        + [f"{k}\t{v}" for k, v in HEADER.items()]
        + ["end_of_head"]
        + [r.replace(" ", "  ") + "\tcomment" for r in rows]
    ).encode("ascii")


def _selection(path, raw, member=None):
    return dict(
        source_digest=sha256(path.read_bytes()).hexdigest(),
        content_digest=sha256(raw).hexdigest(),
        member=member,
        coefficient=(1, 1),
        window=(B, C),
        kind="asin",
        period="1.0",
        family="coefficients",
        component="C",
        replacement="7D0",
    )


@pytest.mark.parametrize(
    "family,component,replacement",
    [
        ("coefficients", "C", "7D0"),
        ("formal", "S", "9D-1"),
    ],
)
@pytest.mark.parametrize("member", [None, "nested/model.gfc"])
def test_exact_edit_and_canonical_roundtrip(
    tmp_path, family, component, replacement, member
):
    raw = _source(ROWS)
    source = tmp_path / "original"
    if member is None:
        source.write_bytes(raw)
    else:
        with ZipFile(source, "w") as archive:
            archive.writestr(member, raw)
            archive.writestr("other", b"unchanged")
    container = source.read_bytes()
    options = _selection(source, raw, member) | dict(
        family=family, component=component, replacement=replacement
    )
    with _record_index(source, member=member, **LIMITS) as index:
        plan = _plan_temporal_edit(index, **options)
        replay = b"".join(_edited_records(index, plan))
        _, before_static, before_temporal, _ = _temporal_source(index)
    expected = ROWS.copy()
    tokens = expected[-1].split()
    tokens[3 if family == "coefficients" else 8] = replacement
    expected[-1] = " ".join(tokens)
    assert replay == _source(expected)
    assert source.read_bytes() == container
    edited = tmp_path / "edited.gfc"
    edited.write_bytes(replay)
    canonical = tmp_path / "canonical.gfc"
    with canonical.open("wb") as stream:
        _encode_temporal_gfc(HEADER, [r.split() for r in reversed(expected)], stream)
    join = datetime(2020, 7, 1)
    probes = [join - timedelta(microseconds=1), join, join + timedelta(days=90)]
    with (
        _record_index(edited, **LIMITS) as left,
        _record_index(canonical, **LIMITS) as right,
    ):
        report = _temporal_roundtrip(
            left, right, epochs=probes, convention=CONVENTION, endpoint="half-open"
        )
        _, _, after_temporal, _ = _temporal_source(left)
    assert (
        after_temporal[(1, 1)][0][1][("asin", 1.0)]["raw"]
        == (before_temporal[(1, 1)][0][1][("asin", 1.0)]["raw"])
    )
    for epoch, checked in zip(probes, report.snapshots, strict=True):
        original = _snapshot(
            before_static, before_temporal, epoch, convention=CONVENTION
        )
        changed = checked.exported[0]
        assert checked.exported == checked.original
        assert changed.responses == original[0].responses
        # Independent response in Julian years, resetting at the second origin.
        delta = 0.0
        if epoch >= join and family == "coefficients":
            years = (epoch - join).total_seconds() / 31557600
            delta = 4 * sin(2 * pi * years)
        # Only a few operations on small dimensionless coefficients: 2e-14
        # is comfortably above round-off and much smaller than the edit.
        assert changed.value[0] - original[0].value[0] == pytest.approx(
            delta, abs=2e-14
        )
        assert changed.value[1] == original[0].value[1]


@pytest.mark.parametrize(
    "overrides",
    [
        {"window": (A, C)},
        {"window": ("20200702.0000", C)},
        {"period": "1"},
        {"kind": "trnd"},
        {"family": "unknown"},
        {"component": "X"},
        {"replacement": "nan"},
        {"replacement": "1 2"},
        {"family": "formal", "replacement": "-1"},
        {"source_digest": "0" * 64},
        {"content_digest": "0" * 64},
        {"member": "wrong"},
    ],
)
def test_invalid_selection_or_token(tmp_path, overrides):
    path = tmp_path / "original"
    raw = _source(ROWS)
    path.write_bytes(raw)
    with _record_index(path, **LIMITS) as index:
        with pytest.raises(ValueError):
            _plan_temporal_edit(index, **(_selection(path, raw) | overrides))
    assert path.read_bytes() == raw


@pytest.mark.parametrize("fault", ["duplicate", "overlap", "orphan", "gap"])
def test_invalid_interval_layouts(tmp_path, fault):
    rows = ROWS.copy()
    if fault == "duplicate":
        rows.append(rows[-1].replace("1.0", "1"))
    elif fault == "overlap":
        rows.extend([f"gfct 1 1 0 0 0 0 0 0 20200601.0000 {C}"])
    elif fault == "orphan":
        rows.pop(-2)
    else:
        rows[-2:] = [r.replace(B, "20200702.0000") for r in rows[-2:]]
    path = tmp_path / "original"
    raw = _source(rows)
    path.write_bytes(raw)
    with _record_index(path, **LIMITS) as index:
        with pytest.raises(ValueError):
            _plan_temporal_edit(index, **_selection(path, raw))
    assert path.read_bytes() == raw


def test_unrelated_gap_preserved_and_absent_family_not_created(tmp_path):
    rows = [r.replace(B, "20200601.0000") if i < 3 else r for i, r in enumerate(ROWS)]
    path = tmp_path / "original"
    raw = _source(rows)
    path.write_bytes(raw)
    with _record_index(path, **LIMITS) as index:
        plan = _plan_temporal_edit(index, **_selection(path, raw))
        replay = b"".join(_edited_records(index, plan))
    assert replay == _source(rows[:-1] + [rows[-1].replace("3 -2", "7D0 -2")])
    path.write_bytes(replay)
    with _record_index(path, **LIMITS) as index:
        _, static, temporal, _ = _temporal_source(index)
        with pytest.raises(ValueError, match="epoch coverage"):
            _snapshot(static, temporal, datetime(2020, 6, 15), convention=CONVENTION)
    # Error columns cannot be created from a declaration that lacks them.
    plain = b"errors  no"
    raw = _source([" ".join(r.split()[:5] + r.split()[9:]) for r in rows])
    raw = raw.replace(b"errors\tcalibrated_and_formal", plain)
    path.write_bytes(raw)
    with _record_index(path, **LIMITS) as index:
        with pytest.raises(ValueError, match="declared error family"):
            _plan_temporal_edit(index, **(_selection(path, raw) | {"family": "formal"}))
