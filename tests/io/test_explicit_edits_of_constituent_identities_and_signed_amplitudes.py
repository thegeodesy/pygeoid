from copy import deepcopy
from io import BytesIO

import pytest

from pygeoid.io._constituent_edits import _constituent_edits
from pygeoid.io._constituent_output import _encode_ocean_tides
from pygeoid.io._polar_records import _combined_tide_records
from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_roundtrip import _tide_roundtrip

HEADER = [
    "modelname Example",
    "product_type ocean_tides",
    "earth_gravity_constant 4D14",
    "radius 6e6",
    "max_degree 2",
    "errors formal",
    "norm unnormalized",
    "water_density 1025.0",
]
ROWS = [
    "ocs 02 00 pro +001.234 -1D-4 2 0 5e-6",
    "acs 2 1 retro -001.234 -2 3 1 4",
    "ccs 2 1 pro 001.234 5 6 7 8",
    "oap 2 0 pro +001.234 0 360.000 0 7",
    "aap 2 1 retro -001.234 2 -12.5 0.1 0.2",
    "cap 2 1 pro 001.234 1 360000000000000000000.123456789 0 1",
    "lovnr 2 -0.3",
    "lovnr 0 0",
]
EDIT = {
    ("ocs", 2, 0, "pro", "+001.234"): {"C": "-2D-4", "doodson": "-001.234"},
    ("acs", 2, 1, "retro", "-001.234"): {"S": "-3"},
    ("ccs", 2, 1, "pro", "001.234"): {"order": "2", "C": "-0.0"},
    ("oap", 2, 0, "pro", "+001.234"): {"doodson": "-001.234"},
    ("aap", 2, 1, "retro", "-001.234"): {"A": "3.00"},
    ("cap", 2, 1, "pro", "001.234"): {"direction": "retro", "P": "-4.25"},
}
EXPECTED = [
    "ocs 02 00 pro -001.234 -2D-4 2 0 5e-6",
    "acs 2 1 retro -001.234 -2 -3 1 4",
    "ccs 2 2 pro 001.234 -0.0 6 7 8",
    "oap 2 0 pro -001.234 0 360.000 0 7",
    "aap 2 1 retro -001.234 3.00 -12.5 0.1 0.2",
    "cap 2 1 retro 001.234 1 -4.25 0 1",
    "lovnr 2 -0.3",
    "lovnr 0 0",
]
LIMITS = dict(
    source_limit=10000, content_limit=10000, line_limit=1000, index_limit=10000
)


def _tokens(lines):
    return [line.split() for line in lines]


def _emit(declarations, records, order):
    out = BytesIO()
    _encode_ocean_tides(declarations, records, out, order=order)
    return out.getvalue()


@pytest.mark.parametrize("layout", ["no", "formal", "calibrated"])
def test_all_six_families_and_input_order(tmp_path, layout):
    header = _tokens([s.replace("errors formal", f"errors {layout}") for s in HEADER])

    def body(lines):
        return [
            r[:7] if layout == "no" and r[0] != "lovnr" else r for r in _tokens(lines)
        ]

    rows, expected = body(ROWS), body(EXPECTED)
    saved = deepcopy((header, rows, EDIT))
    forward = _constituent_edits(header, rows, EDIT)
    reverse = _constituent_edits(header[::-1], rows[::-1], list(EDIT.items())[::-1])
    assert (header, rows, EDIT) == saved
    assert forward.declarations == tuple(map(tuple, header))
    assert forward.records == tuple(map(tuple, expected))
    assert reverse.records == forward.records[::-1]
    assert _emit(*forward, "canonical") == _emit(*reverse, "canonical")
    assert _emit(*forward, "input") != _emit(*reverse, "input")

    path = tmp_path / "edited.gfc"
    path.write_bytes(_emit(*reverse, "canonical"))
    with _record_index(path, **LIMITS) as index:
        inspection = _combined_tide_records(
            index, amplitude_unit="m", phase_unit="degree"
        )
        check = _tide_roundtrip(
            header,
            expected,
            index,
            amplitude_unit="m",
            phase_unit="degree",
            phase_cycle="360",
        )
    assert check.changed_lexemes == ()
    assert inspection.header["errors"] == layout
    assert inspection.header["love"] == {0: 0, 2: -0.3}
    zonal = inspection.cs["ocs", 2, 0, "pro", "-001.234"]
    assert zonal["values"] == (-0.0002, 2)
    assert zonal["sigma"] == (None if layout == "no" else (0, 5e-6))
    inactive = inspection.amplitude_phase["oap", 2, 0, "pro", "-001.234"]
    assert inactive["active_phase"] is False
    assert inactive["phase_token"] == "360.000"
    assert inactive["sigma"] == (None if layout == "no" else (0, 7))
    assert inspection.amplitude_phase["aap", 2, 1, "retro", "-001.234"]["sigma"] == (
        None if layout == "no" else (0.1, 0.2)
    )


def test_simultaneous_swaps_and_collision():
    rows = _tokens(
        [
            "ocs 2 1 pro +001.234 1 2 3 4",
            "ocs 2 1 pro 001.234 5 6 7 8",
            "oap 2 1 pro 001.234 0 -720 9 10",
        ]
    )
    first = ("ocs", 2, 1, "pro", "+001.234")
    second = ("ocs", 2, 1, "pro", "001.234")
    header = _tokens(HEADER)
    with pytest.raises(ValueError, match="Duplicate constituent"):
        _constituent_edits(header, rows, {first: {"doodson": "001.234"}})
    edited = _constituent_edits(
        header,
        rows,
        {
            first: {"doodson": "001.234"},
            second: {"doodson": "+001.234"},
        },
    )
    assert edited.records == (
        ("ocs", "2", "1", "pro", "001.234", "1", "2", "3", "4"),
        ("ocs", "2", "1", "pro", "+001.234", "5", "6", "7", "8"),
        tuple(rows[2]),
    )


@pytest.mark.parametrize(
    "updates",
    [
        [
            (("ocs", 2, 0, "pro", "+001.234"), {"C": "1"}),
            (("ocs", 2, 0, "pro", "+001.234"), {"S": "2"}),
        ],
        [(("ocs", 2, 0, "pro", "001.234"), {"C": "1"})],
        [(("lovnr", 2, 0, "", ""), {"C": "1"})],
        [(("ocs", 2, 0, "pro", "+001.234"), {"sigma_C": "2"})],
        [(("ocs", 2, 0, "pro", "+001.234"), {"A": "2"})],
        [(("ocs", 2, 0, "pro", "+001.234"), {"order": "3"})],
        [(("ocs", 2, 0, "pro", "+001.234"), {"direction": "wrong"})],
        [(("ocs", 2, 0, "pro", "+001.234"), {"doodson": "1"})],
        [(("ocs", 2, 0, "pro", "+001.234"), {"C": "-1 2"})],
        [(("oap", 2, 0, "pro", "+001.234"), {"A": "-1"})],
        [(("oap", 2, 0, "pro", "+001.234"), {"P": float("inf")})],
    ],
)
def test_invalid_edits_leave_source_unchanged(updates):
    header, rows = _tokens(HEADER), _tokens(ROWS)
    saved = deepcopy((header, rows))
    with pytest.raises(ValueError):
        _constituent_edits(header, rows, updates)
    assert (header, rows) == saved


@pytest.mark.parametrize("extra", ["gfc 0 0 1 0", ROWS[0], "unknown record"])
def test_reject_unrepresentable_or_ambiguous_source(extra):
    with pytest.raises(ValueError):
        _constituent_edits(_tokens(HEADER), _tokens(ROWS + [extra]), {})


def test_noop_and_refuse_trailing_metadata():
    header, rows = _tokens(HEADER), _tokens(ROWS)
    copy = _constituent_edits(iter(header), iter(rows), {})
    assert _emit(*copy, "input") == _emit(header, rows, "input")
    for raw in (header, rows):
        raw[0].append("comment")
        with pytest.raises(ValueError):
            _constituent_edits(header, rows, {})
        raw[0].pop()
