from io import BytesIO

import pytest

from pygeoid.io._amplitude_phase import _amplitude_phase
from pygeoid.io._constituent_output import _encode_ocean_tides
from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_records import _tide_records, _tide_sections

HEADER = [
    "modelname X",
    "product_type ocean_tides",
    "max_degree 2",
    "radius 6D6",
    "errors formal",
    "earth_gravity_constant 4e14",
]
ROWS = [
    "ocs 2 1 retro -001.234 -0.0 1.234567890123456789 0 2D-5",
    "lovnr 2 -0.2000",
    "oap 2 1 pro +001.002 0 000.010 2e-6 3D-6",
    "lovnr 0 0.0",
    "ocs 2 1 pro +001.002 2 3 4 5",
    "oap 2 1 retro -001.234 1 -12.3400 0 0",
]
EXPECTED = b"""begin_of_head
product_type ocean_tides
modelname X
earth_gravity_constant 4e14
radius 6D6
max_degree 2
errors formal
end_of_head
lovnr 0 0.0
lovnr 2 -0.2000
oap 2 1 pro +001.002 0 000.010 2e-6 3D-6
ocs 2 1 pro +001.002 2 3 4 5
oap 2 1 retro -001.234 1 -12.3400 0 0
ocs 2 1 retro -001.234 -0.0 1.234567890123456789 0 2D-5
"""


def write(header=HEADER, rows=ROWS, order="canonical"):
    out = BytesIO()
    _encode_ocean_tides(
        (r.split() for r in header), (r.split() for r in rows), out, order=order
    )
    return out.getvalue()


def test_canonical_stream_and_inspection(tmp_path):
    raw = write()
    assert raw == EXPECTED
    assert write(HEADER[::-1], ROWS[::-1]) == EXPECTED
    path = tmp_path / "model.gfc"
    path.write_bytes(raw)
    kw = dict(
        source_limit=10000, content_limit=10000, line_limit=1000, index_limit=10000
    )
    with _record_index(path, **kw) as idx:
        h, cs, _ = _tide_records(idx)
        assert h["declared"] == dict(r.split() for r in HEADER)
        assert h["love"] == {0: 0, 2: -0.2}
        assert cs["ocs", 2, 1, "retro", "-001.234"]["raw"][-3:] == (
            "1.234567890123456789",
            "0",
            "2D-5",
        )
        assert cs["ocs", 2, 1, "retro", "-001.234"]["sigma"] == (0, 2e-5)
        header, pairs, _ = _tide_sections(idx, ("oap",))
        ap = _amplitude_phase(pairs, errors=header["errors"], max_degree=2)
        assert ap["oap", 2, 1, "pro", "+001.002"]["phase_token"] == "000.010"
        assert ap["oap", 2, 1, "retro", "-001.234"]["phase_token"] == "-12.3400"
        assert not ap["oap", 2, 1, "pro", "+001.002"]["active_phase"]


def test_input_order_and_omissions():
    expected = (
        "begin_of_head\n"
        + "\n".join(HEADER)
        + "\nend_of_head\n"
        + "\n".join(ROWS)
        + "\n"
    ).encode("ascii")
    assert write(order="input") == expected
    header = [r.replace("errors formal", "errors no") for r in HEADER]
    rows = ["ocs 0 0 pro +001.000 0 0", "lovnr 0 0"]
    no_errors = write(header, rows)
    assert b"errors no\n" in no_errors and no_errors.endswith(
        b"ocs 0 0 pro +001.000 0 0\n"
    )
    assert b"norm " not in no_errors and b"water_density " not in no_errors


@pytest.mark.parametrize(
    "header,rows,order",
    [
        (HEADER + ["unknown X"], ROWS, "canonical"),
        (HEADER + ["norm fully_normalized", "norm unnormalized"], ROWS, "canonical"),
        (HEADER + ["norm fully_normalized trailing"], ROWS, "canonical"),
        (HEADER, ROWS + ["lovnr 02 1"], "canonical"),
        (HEADER, ROWS + ["ocs 02 01 retro -001.234 1 2 0 0"], "canonical"),
        (HEADER, ROWS + ["oap 2 1 pro +001.002 1 2 0 0"], "canonical"),
        (HEADER, ROWS + ["oap 2 1 pro +001.003 1 2 -1 0"], "canonical"),
        (HEADER, ROWS + ["lovnr 1 2 trailing"], "canonical"),
        (HEADER, ROWS + ["unrecognised 1"], "canonical"),
        (HEADER, ROWS, "anything"),
    ],
)
def test_preflight_failure_before_output(header, rows, order):
    out = BytesIO()
    with pytest.raises(ValueError):
        _encode_ocean_tides(
            (r.split() for r in header), (r.split() for r in rows), out, order=order
        )
    assert out.getvalue() == b""


def test_control_character_is_not_metadata():
    out = BytesIO()
    header = [r.split() for r in HEADER]
    header[0][1] = "X\x00"
    with pytest.raises(ValueError):
        _encode_ocean_tides(header, [r.split() for r in ROWS], out, order="canonical")
    assert not out.getvalue()
