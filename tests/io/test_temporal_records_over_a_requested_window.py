from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_partition import _temporal_partition

A = "20240228.1200"
B = "20240229.0000"
C = "20240229.1200"
D = "20240301.0000"
START = "20240228.2359"
END = "20240229.2359"
LIMITS = dict(
    source_limit=10000, content_limit=10000, line_limit=1000, index_limit=1000
)


def _member():
    # Deliberately unordered windows and contributions, mixed line endings,
    # exact lexemes (including zero and uncertainty fields), no final newline.
    return (
        b"format icgem2.0\r\nerrors calibrated_and_formal\nmax_degree 2\n"
        b"tide_system zero_tide\nend_of_head\r\n"
        b"gfc\t0 0 1 0 0 0 0 0 static comment\r\n"
        + f"gfct 2 1 7 0 1 2 3 4 {B} {D}\n".encode()
        + f"trnd 2 1 -1 0 1 2 3 4 {A} {B}\r\n".encode()
        + f"gfct 2 0 5 0 1 2 3 4 {C} {D}\n".encode()
        + f"acos 2 1 3 4 1 2 3 4 {B} {D} 1.000 comment\r\n".encode()
        + f"gfct 2 0 0 0 1 2 3 4 {A} {C}\n".encode()
        + f"gfct 2 1 2 0 1 2 3 4 {A} {B}\r\n".encode()
        + f"asin 2 0 -2 0 1 2 3 4 {A} {C} 0.50".encode()
    )


def _ordinals(terms):
    return [t.ordinal for t in terms]


@pytest.mark.parametrize("archived", [False, True])
def test_partition_and_exact_source_spans(tmp_path, archived):
    raw = _member()
    path = tmp_path / ("source.zip" if archived else "source.gfc")
    if archived:
        with ZipFile(path, "w") as z:
            z.writestr("readme.txt", "not a model")
            z.writestr("data/model.gfc", raw)
    else:
        path.write_bytes(raw)
    source = path.read_bytes()
    member = "data/model.gfc" if archived else None
    with _record_index(path, member=member, **LIMITS) as index:
        p = _temporal_partition(index, START, END, endpoint="half-open")
        assert p == _temporal_partition(index, START, END, endpoint="half-open")
    # The immutable spans survive closing the record index and moving the
    # file; independent source byte slices and line starts are exact.
    target = tmp_path / "moved"
    path.rename(target)
    with _record_index(target, member=member, **LIMITS) as reopened:
        assert p == _temporal_partition(reopened, START, END, endpoint="half-open")
    assert p.source_digest == sha256(source).hexdigest()
    assert p.content_digest == sha256(raw).hexdigest()
    assert p.member == member
    assert p.requested == (START, END) and p.endpoint == "half-open"
    assert dict(p.header)[b"errors"] == "calibrated_and_formal"
    assert dict(p.header)[b"tide_system"] == "zero_tide"
    assert _ordinals(p.static) == [5]
    assert p.static[0].window is None and p.static[0].keyword == "gfc"
    assert [(s.start, s.end) for s in p.slices] == [
        (START, B),
        (B, C),
        (C, END),
    ]
    # At B the 2,1 term changes while 2,0 remains; at C the latter changes.
    assert [_ordinals(s.terms) for s in p.slices] == [
        [7, 10, 11, 12],
        [6, 9, 10, 12],
        [6, 8, 9],
    ]
    assert _ordinals(p.at(START)) == [5, 7, 10, 11, 12]
    assert _ordinals(p.at(B)) == [5, 6, 9, 10, 12]
    assert _ordinals(p.at(C)) == [5, 6, 8, 9]
    assert _ordinals(p.at("20240228.2359")) == _ordinals(p.at(START))
    assert _ordinals(p.at("20240229.1159")) == [5, 6, 9, 10, 12]
    for t in (A, END, D, "20240229"):
        with pytest.raises(ValueError):
            p.at(t)

    lines = raw.splitlines(keepends=True)
    for s in (p.static[0], *(t for sl in p.slices for t in sl.terms)):
        offset = sum(map(len, lines[: s.ordinal]))
        assert (s.start, s.end) == (offset, offset + len(lines[s.ordinal]))
        assert raw[s.start : s.end] == lines[s.ordinal]
    t = next(t for t in p.slices[0].terms if t.ordinal == 7)
    assert t.window == (A, B)  # clipped request does not reset term origin
    u = next(t for t in p.slices[-1].terms if t.ordinal == 9)
    assert u.coefficient == (2, 1) and u.raw_period == "1.000"
    assert u.window == (B, D) and u.keyword == "acos"
    assert next(t for t in p.slices[0].terms if t.ordinal == 12).raw_period == "0.50"
    z = next(t for t in p.slices[0].terms if t.ordinal == 10)
    assert raw[z.start : z.end].split()[3] == b"0"  # declared zero remains
    assert all(t.coefficient != (1, 0) for s in p.slices for t in s.terms)


def _write(path, records, *, version="icgem2.0"):
    path.write_text(
        f"format {version}\nerrors no\nmax_degree 2\nend_of_head\n"
        + "\n".join(records)
        + "\n"
    )


def test_request_end_exclusive_and_static_only(tmp_path):
    path = tmp_path / "model"
    _write(path, ["gfc 0 0 1 0", f"gfct 2 1 0 0 {A} {B}"])
    with _record_index(path, **LIMITS) as index:
        p = _temporal_partition(index, A, B, endpoint="half-open")
        assert len(p.slices) == 1 and _ordinals(p.at(A)) == [4, 5]
        with pytest.raises(ValueError, match="coverage"):
            _temporal_partition(index, B, C, endpoint="half-open")
        with pytest.raises(ValueError, match="coverage"):
            _temporal_partition(index, A, C, endpoint="half-open")
    for version in ("icgem1.0", "icgem2.0"):
        _write(path, ["gfc 0 0 0 0"], version=version)
        with _record_index(path, **LIMITS) as index:
            p = _temporal_partition(index, A, D, endpoint="half-open")
            assert len(p.slices) == 1 and p.slices[0].terms == ()
            assert _ordinals(p.at(C)) == [4]


@pytest.mark.parametrize(
    "fault",
    [
        "gap",
        "overlap",
        "duplicate",
        "orphan",
        "static conflict",
        "missing beginning",
        "missing ending",
        "legacy",
    ],
)
def test_unresolved_temporal_coverage(tmp_path, fault):
    path = tmp_path / "model"
    rows = ["gfc 0 0 1 0", f"gfct 2 1 0 0 {A} {B}"]
    version = "icgem2.0"
    if fault == "gap":
        rows.append(f"gfct 2 1 2 0 {C} {D}")
    elif fault == "overlap":
        rows.append(f"gfct 2 1 2 0 {START} {D}")
    elif fault == "duplicate":
        rows.append(rows[-1])
    elif fault == "orphan":
        rows.append(f"trnd 2 1 1 0 {B} {D}")
    elif fault == "static conflict":
        rows.append("gfc 2 1 0 0")
    elif fault == "missing beginning":
        rows[1] = f"gfct 2 1 0 0 {B} {D}"
    elif fault == "legacy":
        rows[1] = "gfct 2 1 0 0 20240228"
        version = "icgem1.0"
    _write(path, rows, version=version)
    with _record_index(path, **LIMITS) as index:
        expected = {
            "gap": "coverage",
            "overlap": "Overlapping",
            "duplicate": "Duplicate",
            "orphan": "Orphan",
            "static conflict": "Conflicting",
            "missing beginning": "coverage",
            "missing ending": "coverage",
            "legacy": "legacy",
        }
        with pytest.raises(ValueError, match=expected[fault]):
            _temporal_partition(index, A, D, endpoint="half-open")


def test_ambiguous_or_invalid_endpoints(tmp_path):
    path = tmp_path / "model"
    _write(path, [f"gfct 2 1 0 0 {A} {D}"])
    with _record_index(path, **LIMITS) as index:
        for start, end, rule in (
            ("20240228", D, "half-open"),
            (A, "20240301", "half-open"),
            ("20230229.1200", D, "half-open"),
            (A, "20240301.2400", "half-open"),
            (D, A, "half-open"),
            (A, A, "half-open"),
            (A, D, "closed"),
            (A, D, None),
        ):
            with pytest.raises(ValueError):
                _temporal_partition(index, start, end, endpoint=rule)
    with pytest.raises(ValueError, match="closed"):
        _temporal_partition(index, A, D, endpoint="half-open")
