from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from pygeoid.io._constituent_output import _encode_ocean_tides
from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_roundtrip import _tide_roundtrip

HEADER = [
    "modelname Test",
    "product_type ocean_tides",
    "max_degree 2",
    "radius 6D6",
    "errors formal",
    "earth_gravity_constant 4e14",
]
ROWS = [
    "ocs 002 00 pro +001.234 -1D-4 1.234567890123456789 0 2e-6",
    "oap 2 0 pro +001.234 0 360.000 0 7",
    "acs 2 1 retro -001.234 -2 3 1 4",
    "aap 2 1 retro -001.234 2 -12.5 0.1 0.2",
    "ccs 2 1 pro 001.234 5 6 7 8",
    "cap 2 1 pro 001.234 1 360000000000000000000.123456789 0 0",
    "lovnr 2 -0.3",
    "lovnr 0 0",
]
LIMITS = dict(
    source_limit=10000, content_limit=10000, line_limit=1000, index_limit=10000
)
OPTIONS = dict(amplitude_unit="m", phase_unit="degrees", phase_cycle="360")


def emit(path, rows=ROWS, header=HEADER, *, member=None, order="canonical"):
    out = BytesIO()
    _encode_ocean_tides(
        [row.split() for row in header], [row.split() for row in rows], out, order=order
    )
    raw = out.getvalue()
    if member:
        with ZipFile(path, "w") as z:
            z.writestr("unrelated", b"other member")
            z.writestr(member, raw)
    else:
        path.write_bytes(raw)
    return raw


def compare(path, *, member=None, **kwargs):
    with _record_index(path, member=member, **LIMITS) as index:
        return _tide_roundtrip(
            [row.split() for row in HEADER],
            [row.split() for row in ROWS],
            index,
            **(OPTIONS | kwargs),
        )


def test_canonical_mixed_exchange_identity_and_exact_lexemes(tmp_path):
    path = tmp_path / "field.zip"
    member = "nested/model.gfc"
    raw = emit(path, ROWS[::-1], HEADER[::-1], member=member)
    result = compare(path, member=member)
    out = result.inspection
    assert result.changed_lexemes == ()
    assert out.source == (
        sha256(path.read_bytes()).hexdigest(),
        sha256(raw).hexdigest(),
        member,
    )
    # Distinct signed lexical frequency labels must remain distinct,
    # even though 001.234 and +001.234 denote the same decimal value.
    assert set(out.cs) == {
        ("ocs", 2, 0, "pro", "+001.234"),
        ("acs", 2, 1, "retro", "-001.234"),
        ("ccs", 2, 1, "pro", "001.234"),
    }
    assert set(out.amplitude_phase) == {
        ("oap", 2, 0, "pro", "+001.234"),
        ("aap", 2, 1, "retro", "-001.234"),
        ("cap", 2, 1, "pro", "001.234"),
    }
    row = out.cs["ocs", 2, 0, "pro", "+001.234"]
    assert row["zonal"] and row["raw"][5:7] == ("-1D-4", "1.234567890123456789")
    assert row["sigma"] == (0.0, 2e-6)
    assert (
        out.amplitude_phase["oap", 2, 0, "pro", "+001.234"]["phase_token"] == "360.000"
    )
    assert out.header["love"] == {0: 0.0, 2: -0.3}
    assert "water_density" not in out.header["declared"]
    assert result.phase_residuals == {
        ("oap", 2, 0, "pro", "+001.234"): None,
        ("aap", 2, 1, "retro", "-001.234"): Fraction(0),
        ("cap", 2, 1, "pro", "001.234"): Fraction(0),
    }
    assert out.units == ("m", "degrees")
    # Input-order canonical writer has the same semantic identity.
    plain = tmp_path / "input_order"
    emit(plain, order="input")
    assert compare(plain).changed_lexemes == ()


def test_circular_phase_and_undefined_zero_amplitude(tmp_path):
    path = tmp_path / "field"
    changed = ROWS.copy()
    # A zero-amplitude phase may differ arbitrarily; still retain both
    # tokens and do not change the error declaration.
    changed[1] = changed[1].replace("360.000", "-12.345")
    changed[3] = changed[3].replace("-12.5", "347.5")
    # Independent exact arithmetic: 360*10**18 is an integer number
    # of cycles. A binary64 phase comparison would lose the fractional
    # part at this scale.
    changed[5] = changed[5].replace("360000000000000000000.123456789", ".123456789")
    raw = emit(path, changed)
    result = compare(path)
    assert tuple(item[0] for item in result.changed_lexemes) == tuple(
        result.phase_residuals
    )
    assert tuple(item[1][6] for item in result.changed_lexemes) == (
        "360.000",
        "-12.5",
        "360000000000000000000.123456789",
    )
    assert tuple(item[2][6] for item in result.changed_lexemes) == (
        "-12.345",
        "347.5",
        ".123456789",
    )
    assert tuple(result.phase_residuals.values()) == (None, Fraction(0), Fraction(0))
    assert path.read_bytes() == raw  # no phase normalisation or export rewrite

    changed[5] = changed[5].replace(".123456789", ".1234567890000000001")
    emit(path, changed)
    with pytest.raises(ValueError, match="phase"):
        compare(path)
    accepted = compare(path, phase_atol="1e-18")
    assert accepted.phase_residuals["cap", 2, 1, "pro", "001.234"] == Fraction(
        1, 10**19
    )


@pytest.mark.parametrize(
    "operation",
    [
        lambda r: r[1:],  # missing representation rather than converting it
        lambda r: [r[0].replace("+001.234", "+1.234"), *r[1:]],
        lambda r: [r[0].replace("pro", "retro"), *r[1:]],
        lambda r: [
            r[0].replace("1.234567890123456789", "1.234567890123456788"),
            *r[1:],
        ],
        lambda r: [r[0].replace("2e-6", "3e-6"), *r[1:]],
        lambda r: [r[0], r[1].replace("0 360.000", "1e-9 360.000"), *r[2:]],
        lambda r: [r[0], r[1].replace("0 7", "0 8"), *r[2:]],
        lambda r: r[:-1],  # declared zero Love number is not an omission
    ],
)
def test_reject_semantic_change(tmp_path, operation):
    path = tmp_path / "field"
    emit(path, operation(ROWS))
    with pytest.raises(ValueError):
        compare(path)


def test_reject_declared_defaults_noncanonical_framing_and_invalid_cycle(tmp_path):
    path = tmp_path / "field"
    emit(path, header=HEADER + ["water_density 1025"])
    with pytest.raises(ValueError, match="declarations"):
        compare(path)
    raw = emit(path)
    # A comment on the header could be silently dropped by inspection,
    # but a canonical exchange must retain the supported declarations.
    path.write_bytes(raw.replace(b"modelname Test\n", b"modelname Test comment\n"))
    with pytest.raises(ValueError, match="canonical"):
        compare(path)
    path.write_bytes(raw + b"unknown\n")
    with pytest.raises(ValueError, match="unrepresentable"):
        compare(path)
    path.write_bytes(raw)
    for update in (
        dict(phase_cycle="0"),
        dict(phase_cycle="-360"),
        dict(phase_cycle="180"),
        dict(phase_unit="m"),
        dict(phase_unit="dimensionless"),
        dict(phase_atol="180"),
        dict(phase_atol="-1"),
        dict(phase_unit=None),
        dict(amplitude_unit=""),
    ):
        with pytest.raises(ValueError):
            compare(path, **update)


def test_declared_fractional_cycle_wrap(tmp_path):
    # Explicit turn unit; no hard-coded degree conversion.
    header = [line.split() for line in HEADER]
    rows = ["oap 2 1 pro 001.234 2 -0.25 0 0".split()]
    replayed = ["oap 2 1 pro 001.234 2 0.75 0 0"]
    path = tmp_path / "field"
    emit(path, replayed)
    with _record_index(path, **LIMITS) as index:
        out = _tide_roundtrip(
            header, rows, index, amplitude_unit="m", phase_unit="turn", phase_cycle="1"
        )
    assert tuple(out.phase_residuals.values()) == (Fraction(0),)
    assert len(out.changed_lexemes) == 1


@pytest.mark.parametrize("errors", ["no", "calibrated"])
def test_uncertainty_declaration_is_not_inferred(tmp_path, errors):
    header = [s.replace("errors formal", f"errors {errors}") for s in HEADER]
    rows = [
        r
        if errors == "calibrated" or r.startswith("lovnr")
        else " ".join(r.split()[:7])
        for r in ROWS
    ]
    path = tmp_path / "native"
    emit(path, rows, header)
    with _record_index(path, **LIMITS) as index:
        result = _tide_roundtrip(
            [s.split() for s in header], [s.split() for s in rows], index, **OPTIONS
        )
    assert result.inspection.header["errors"] == errors
    expected = None if errors == "no" else (0, 7)
    assert (
        result.inspection.amplitude_phase["oap", 2, 0, "pro", "+001.234"]["sigma"]
        == expected
    )
    assert result.changed_lexemes == ()


def test_radian_cycle_printing_tolerance_and_lexical_evidence(tmp_path):
    path = tmp_path / "rad"
    rows = ["oap 2 1 pro 001.234 2 0 0 0"]
    emit(path, ["oap 2 1 pro 001.234 2 6.283185307179586 0 0"])
    kw = dict(
        amplitude_unit="m",
        phase_unit="rad",
        phase_cycle="6.283185307179586476925286766559",
    )
    with _record_index(path, **LIMITS) as index:
        with pytest.raises(ValueError, match="phase"):
            _tide_roundtrip([h.split() for h in HEADER], [rows[0].split()], index, **kw)
        result = _tide_roundtrip(
            [h.split() for h in HEADER],
            [rows[0].split()],
            index,
            phase_atol="1e-15",
            **kw,
        )
    expected = -Fraction("0.000000000000000476925286766559")
    assert tuple(result.phase_residuals.values()) == (expected,)

    changed = ROWS.copy()
    changed[0] = changed[0].replace("-1D-4", "-.0001")
    changed[6] = changed[6].replace("-0.3", "-3e-1")
    emit(path, changed)
    semantic = compare(path)
    assert {key for key, _, _ in semantic.changed_lexemes} == {
        ("ocs", 2, 0, "pro", "+001.234"),
        ("lovnr", 2),
    }
