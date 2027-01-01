from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from math import cos, pi, sin

import numpy as np
import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_output import _encode_temporal_gfc
from pygeoid.io._temporal_roundtrip import _temporal_roundtrip
from pygeoid.models._epoch_coefficients import _epoch_coefficients

HEADER = dict(
    modelname="Synthetic",
    product_type="gravity_field",
    earth_gravity_constant="4D0",
    radius="2.0",
    max_degree="2",
    errors="calibrated_and_formal",
    norm="fully_normalized",
    tide_system="zero_tide",
    format="icgem2.0",
)
A = "20200101.0000"
B = "20200229.0000"
D = "20210301.0000"
ORIGIN_A = datetime(2020, 1, 1)
JOIN = datetime(2020, 2, 29)
END = datetime(2021, 3, 1)
ROWS = [
    "gfc 0 0 1 0 0 0 0 0",
    "gfc 1 0 0 -0.0 1 2 3 4",
    f"gfct 1 1 2 -1 1 2 3 4 {A} {B}",
    f"trnd 1 1 -4 2 1 2 3 4 {A} {B}",
    f"asin 1 1 3 -2 1 2 3 4 {A} {B} 0.50",
    f"acos 1 1 -1 4 1 2 3 4 {A} {B} 0.75",
    f"gfct 1 1 8 1 5 6 7 8 {B} {D}",
    f"trnd 1 1 1 -3 5 6 7 8 {B} {D}",
    f"asin 1 1 -2 1 5 6 7 8 {B} {D} 0.2500",
    f"acos 1 1 5 -6 5 6 7 8 {B} {D} 1D0",
]
EPOCHS = (
    JOIN - timedelta(microseconds=1),
    JOIN,
    JOIN + timedelta(microseconds=1),
    JOIN + timedelta(days=60),
    JOIN + timedelta(days=250),
)
LIMITS = dict(
    source_limit=10000, content_limit=10000, line_limit=1000, index_limit=1000
)
OPTIONS = dict(epochs=EPOCHS, convention="gregorian-julian-year", endpoint="half-open")


def original(path):
    # Source has comments, noncanonical whitespace and declaration order.
    lines = ["source comment", "begin_of_head"]
    lines.extend(f"{k}\t  {v}" for k, v in reversed(tuple(HEADER.items())))
    lines.append("end_of_head")
    lines.extend(r + "   comment" for r in ROWS)
    path.write_bytes("\r\n".join(lines).encode("ascii"))
    return path


def exported(path, rows=ROWS, header=HEADER):
    with path.open("wb") as stream:
        _encode_temporal_gfc(header, [r.split() for r in rows], stream)
    return path


def verify(src, dst, **options):
    with (
        _record_index(src, **LIMITS) as left,
        _record_index(dst, **LIMITS) as right,
    ):
        return _temporal_roundtrip(left, right, **(OPTIONS | options))


def _elapsed(epoch, origin):
    return (epoch - origin).total_seconds() / 31557600


def _analytic(epoch):
    # Independent closed-form controls from literal amplitudes, no parser
    # or library temporal factor calculation.
    if epoch < JOIN:
        t = _elapsed(epoch, ORIGIN_A)
        f, g = sin(2 * pi * t / 0.5), cos(2 * pi * t / 0.75)
        return (2 - 4 * t + 3 * f - g, -1 + 2 * t - 2 * f + 4 * g), (g, f, t)
    t = _elapsed(epoch, JOIN)
    f, g = sin(2 * pi * t / 0.25), cos(2 * pi * t)
    return (8 + t - 2 * f + 5 * g, 1 - 3 * t + f - 6 * g), (g, f, t)


def _packed_control(epoch):
    # Independent assembly using the existing packed snapshot operation
    # on a complete explicit degree-one subset. Numerical years are
    # relative to this epoch, so the target in that coordinate is zero.
    a, b, d = [_elapsed(t, epoch) for t in (ORIGIN_A, JOIN, END)]
    entries = [
        [(None, None, [1, 0], ())],
        [(None, None, [0, -0.0], ())],
        [
            (
                a,
                b,
                [2, -1],
                [
                    ("linear", [-4, 2], a, None),
                    ("sine", [3, -2], a, 0.5),
                    ("cosine", [-1, 4], a, 0.75),
                ],
            ),
            (
                b,
                d,
                [8, 1],
                [
                    ("linear", [1, -3], b, None),
                    ("sine", [-2, 1], b, 0.25),
                    ("cosine", [5, -6], b, 1.0),
                ],
            ),
        ],
    ]
    model, _ = _epoch_coefficients(
        1,
        entries,
        year=0.0,
        convention="gregorian-julian-year",
    )
    return model.cosine[-1], model.sine[-1]


def test_canonical_export_values_around_a_join(tmp_path):
    src = original(tmp_path / "original.gfc")
    # Record order can differ because the canonical writer retains the
    # supplied order. The independent reader groups by identity/window.
    dst = exported(tmp_path / "canonical.gfc", list(reversed(ROWS)))
    report = verify(src, dst)
    assert report.static_support == ((0, 0), (1, 0))
    assert report.variable_support == ((1, 1),)
    assert report.errors == "calibrated_and_formal"
    assert report.source[0] == sha256(src.read_bytes()).hexdigest()
    assert report.export[0] == sha256(dst.read_bytes()).hexdigest()
    assert report.source != report.export
    for e, snapshot in zip(EPOCHS, report.snapshots, strict=True):
        assert snapshot.epoch == e and snapshot.original == snapshot.exported
        explicit, zero, changing = snapshot.exported
        assert explicit.coefficient == (0, 0) and explicit.value == (1, 0)
        assert zero.coefficient == (1, 0) and zero.value == (0, 0)
        assert np.signbit(zero.value[1])
        assert changing.coefficient == (1, 1)
        expected, factors = _analytic(e)
        np.testing.assert_allclose(changing.value, expected, atol=5e-14, rtol=0)
        np.testing.assert_allclose(
            changing.value, _packed_control(e), atol=5e-14, rtol=0
        )
        assert changing.responses[0] == ("gfct", None, 1.0)
        assert [r[0] for r in changing.responses[1:]] == ["acos", "asin", "trnd"]
        np.testing.assert_allclose(
            [r[2] for r in changing.responses[1:]], factors, atol=4e-15, rtol=0
        )
        assert changing.window == ((A, B) if e < JOIN else (B, D))
        assert [r[1] for r in changing.responses[1:]] == (
            ["0.75", "0.50", None] if e < JOIN else ["1D0", "0.2500", None]
        )
    join = report.snapshots[1].exported[-1]
    assert join.value == (13, -5)
    assert join.responses[1:] == (
        ("acos", "1D0", 1.0),
        ("asin", "0.2500", 0.0),
        ("trnd", None, 0.0),
    )
    assert report.snapshots[-1].exported[-1].responses[1][2] < 0
    assert report.snapshots[-1].exported[-1].responses[2][2] < 0


@pytest.mark.parametrize(
    "fault,expected",
    [
        ("origin", "origins changed"),
        ("period", "kind or period changed"),
        ("trend", "amplitude lexemes changed"),
        ("dropped zero", "support changed"),
        ("errors layout", "header or error layout changed"),
        ("error values", "error columns changed"),
    ],
)
def test_detect_valid_but_altered_exports(tmp_path, fault, expected):
    src = original(tmp_path / "original.gfc")
    rows = ROWS.copy()
    header = HEADER.copy()
    if fault == "origin":
        rows = [r.replace(A, "20200102.0000") for r in rows]
    elif fault == "period":
        rows[8] = rows[8].replace("0.2500", "0.3")
    elif fault == "trend":
        rows[3] = rows[3].replace("-4 2", "4 2")
    elif fault == "dropped zero":
        rows.pop(1)
    elif fault == "errors layout":
        header["errors"] = "formal"
        rows = [" ".join(r.split()[:5] + r.split()[7:]) for r in rows]
    elif fault == "error values":
        rows[6] = rows[6].replace("5 6 7 8", "7 8 5 6")
    # Every mutated export is valid on its own. Writer validation alone
    # could not detect this corruption of the original semantics.
    dst = exported(tmp_path / "altered.gfc", rows, header)
    with pytest.raises(ValueError, match=expected):
        verify(src, dst)


def test_invalid_probes_and_noncanonical_output(tmp_path):
    src = original(tmp_path / "original.gfc")
    dst = exported(tmp_path / "canonical.gfc")
    for kw in (
        {"epochs": []},
        {"epochs": [date(2020, 2, 29)]},
        {"epochs": [JOIN.replace(tzinfo=UTC)]},
        {"epochs": [END]},
        {"convention": "unknown"},
        {"endpoint": "closed"},
    ):
        with pytest.raises(ValueError):
            verify(src, dst, **kw)
    canonical = dst.read_bytes()
    dst.write_bytes(canonical.replace(b"gfc 0 0 1 0 0 0 0 0\n", b"gfc 0 0 1 0 0 0\n"))
    with pytest.raises(ValueError, match="Incomplete static term"):
        verify(src, dst)
    dst.write_bytes(
        canonical.replace(b"gfc 0 0 1 0 0 0 0 0\n", b"gfc 0 0 1 0 0 0 0 0 99\n")
    )
    with pytest.raises(ValueError, match="field count"):
        verify(src, dst)


def test_legacy_temporal_origin_not_inferred(tmp_path):
    header = HEADER | {"format": "icgem1.0", "errors": "no"}
    rows = ["gfct 1 1 1 2 20200229", "trnd 1 1 -1 1"]
    src = exported(tmp_path / "legacy.gfc", rows, header)
    dst = exported(tmp_path / "legacy-copy.gfc", rows, header)
    with pytest.raises(ValueError, match="version-two"):
        verify(src, dst)


def test_declared_gap_not_filled_even_when_sources_agree(tmp_path):
    rows = ROWS[:6] + [r.replace(B, "20200301.0000") for r in ROWS[6:]]
    src = exported(tmp_path / "gap-source.gfc", rows)
    dst = exported(tmp_path / "gap-copy.gfc", rows)
    with pytest.raises(ValueError, match="epoch coverage"):
        verify(src, dst, epochs=[JOIN])
    present = verify(
        src, dst, epochs=[JOIN - timedelta(seconds=1), datetime(2020, 3, 1)]
    )
    assert present.snapshots[1].exported[-1].window[0] == "20200301.0000"


def test_matching_invalid_headers_do_not_certify_canonical_output(tmp_path):
    original = exported(tmp_path / "original.gfc")
    lines = original.read_bytes().splitlines(keepends=True)
    raw = b"".join(line for line in lines if not line.startswith(b"radius "))
    original.write_bytes(raw)
    altered = tmp_path / "altered.gfc"
    altered.write_bytes(raw)
    with pytest.raises(ValueError, match="radius"):
        verify(original, altered)
