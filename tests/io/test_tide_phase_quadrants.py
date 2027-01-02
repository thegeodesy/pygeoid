"""Explicit synthetic signed quadratures retained by ocean-tide encoding."""

from fractions import Fraction
from io import BytesIO
from math import cos, radians, sin, sqrt
from zipfile import ZipFile

import numpy as np
import pytest

from pygeoid.io._constituent_output import _constituent_output, _encode_ocean_tides
from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_roundtrip import _tide_roundtrip

# Independent quadrature table for the *declared test convention*
# A cos(theta - P) = C cos(theta) + S sin(theta). The encoder itself
# does not convert AP to CS, reconstruct a frequency or interpret
# propagation directions. Each representation is supplied independently.
Q = sqrt(2)
CASES = [
    ("0", 2, 2, 0),
    ("45", 2, Q, Q),
    ("90", 2, 0, 2),
    ("135", 2, -Q, Q),
    ("180", 2, -2, 0),
    ("225", 2, -Q, -Q),
    ("270", 2, 0, -2),
    ("315", 2, Q, -Q),
    ("360.000", 2, 2, 0),
    ("-90", 2, 0, -2),
    ("123.456", 0, 0, 0),
]
LIMITS = dict(
    source_limit=40_000, content_limit=30_000, line_limit=256, index_limit=12_000
)
# AP phase-to-quadrature arithmetic incurs trig and degree conversion
# round-off, at amplitude 2. Allow a few binary64 ulps on this scale.
QUADRATURE_ATOL = 2e-15


def _fixture(errors):
    header = [
        s.split()
        for s in (
            "modelname Quadrants",
            "product_type ocean_tides",
            "earth_gravity_constant 4e14",
            "radius 6e6",
            "max_degree 2",
            f"errors {errors}",
            "norm fully_normalized",
        )
    ]
    rows, expected = [], {}
    # Reuse each textual negative wave code in both propagation directions
    # to catch a collision if either the sign or direction were discarded.
    for direction in ("pro", "retro"):
        for index, (phase, amplitude, c, s) in enumerate(CASES):
            code = f"-001.{index:04d}"
            identity = (2, 1, direction, code)
            cs_errors = ["0.01", "0.02"] if errors != "no" else []
            ap_errors = ["0", "0.125"] if errors != "no" else []
            rows.extend(
                (
                    ["ocs", "2", "1", direction, code, str(c), str(s), *cs_errors],
                    [
                        "oap",
                        "2",
                        "1",
                        direction,
                        code,
                        str(amplitude),
                        phase,
                        *ap_errors,
                    ],
                )
            )
            expected[identity] = (phase, amplitude, c, s)
    return header, rows, expected


@pytest.mark.parametrize("errors", ["no", "formal", "calibrated"])
@pytest.mark.parametrize("order", ["input", "canonical"])
def test_quadrants_reopened_in_both_directions(tmp_path, errors, order):
    header, rows, expected = _fixture(errors)
    # Exercise the actual individual-row and complete ocean encoders;
    # reversed input order must not exchange pro/retro or record family.
    records = rows[::-1]
    for tokens in records:
        encoded = _constituent_output(tokens, errors=errors, max_degree=2)
        assert encoded == " ".join(tokens) + "\n"
    stream = BytesIO()
    _encode_ocean_tides(header, records, stream, order=order)
    payload = stream.getvalue()
    path = tmp_path / "quadrants.zip"
    member = "selected/tides.gfc"
    with ZipFile(path, "w") as archive:
        archive.writestr(member, payload)
        archive.writestr("unselected.txt", b"not the tide records")
    before = path.read_bytes()
    with _record_index(path, member=member, **LIMITS) as index:
        result = _tide_roundtrip(
            header,
            rows,
            index,
            amplitude_unit="m",
            phase_unit="degree",
            phase_cycle="360",
        )
    actual = result.inspection
    assert actual.units == ("m", "degree")
    assert result.changed_lexemes == ()
    assert actual.header["errors"] == errors
    assert set(actual.cs) == {("ocs", *key) for key in expected}
    assert set(actual.amplitude_phase) == {("oap", *key) for key in expected}
    for key, (phase, amplitude, c, s) in expected.items():
        pair = actual.cs["ocs", *key]
        polar = actual.amplitude_phase["oap", *key]
        assert pair["values"] == (c, s)
        assert pair["sigma"] == ((0.01, 0.02) if errors != "no" else None)
        assert polar["sigma"] == ((0, 0.125) if errors != "no" else None)
        assert polar["phase_token"] == phase and polar["amplitude"] == amplitude
        assert polar["conversion"] == "inspection only"
        if amplitude == 0:
            # Undefined phase retains its token and phase uncertainty;
            # neither representation fabricates a nonzero quadrature.
            assert not polar["active_phase"]
            assert pair["values"] == (0, 0)
            assert result.phase_residuals["oap", *key] is None
        else:
            assert polar["active_phase"]
            assert result.phase_residuals["oap", *key] == Fraction(0)
            # Independently interpret the reopened AP numbers using the
            # test convention only, not a physical AP-to-Stokes conversion.
            p = radians(polar["phase"])
            derived = (polar["amplitude"] * cos(p), polar["amplitude"] * sin(p))
            np.testing.assert_allclose(derived, [c, s], rtol=0, atol=QUADRATURE_ATOL)
            for actual_value, expected_value in zip(
                pair["values"], (c, s), strict=True
            ):
                assert np.sign(actual_value) == np.sign(expected_value)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "bad",
    [
        ["oap", "2", "1", "pro", "-001.0000", "-2", "90"],
        ["oap", "2", "1", "pro", "-001.0000", "2", "NaN"],
        ["ocs", "2", "1", "unknown", "-001.0000", "0", "2"],
    ],
)
def test_invalid_quadrature_records_are_refused_before_writing(bad):
    header, _, _ = _fixture("no")
    with pytest.raises(ValueError):
        _constituent_output(bad, errors="no", max_degree=2)
    destination = BytesIO()
    with pytest.raises(ValueError):
        _encode_ocean_tides(header, [bad], destination, order="canonical")
    assert destination.getvalue() == b""
