from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._polar_records import _combined_tide_records
from pygeoid.io._record_index import _record_index

RAW = (
    b"ocs preamble only\r\n"
    b"begin_of_head\n"
    b"product_type ocean_tides\n"
    b"modelname Mix\n"
    b"earth_gravity_constant 4e14\n"
    b"radius 6e6\n"
    b"max_degree 2\n"
    b"errors formal\n"
    b"norm unnormalized\n"
    b"water_density 1030\n"
    b"phase_units degrees (source evidence)\r\n"
    b"end_of_head\n"
    b"lovnr 2 -3D-1 note\n"
    b"ocs 2 0 pro +001.234 1 -2 3 4 cs-comment\n"
    b"oap 2 0 pro +001.234 0 360.000 0 7 ap-comment\n"
    b"unknown\r\n"
    b"acs 2 1 retro -001.234 -5 6 7 8\n"
    b"aap 2 1 retro -001.234 2 -12.5 0.1 0.2\n"
    b"ccs 2 1 pro 001.234 5 6 7 8\n"
    b"cap 2 1 pro 001.234 3 45 0.2 0.4\n"
    b"unknown\r\n"
)

LIMITS = dict(source_limit=4096, content_limit=4096, line_limit=100, index_limit=1024)


def test_mixed_inspection(tmp_path):
    p = tmp_path / "file.zip"
    with ZipFile(p, "w") as z:
        z.writestr("source", RAW)
    with _record_index(p, member="source", **LIMITS) as index:
        mixed = _combined_tide_records(index, amplitude_unit="m", phase_unit="degrees")
    assert mixed.source == (
        sha256(p.read_bytes()).hexdigest(),
        sha256(RAW).hexdigest(),
        "source",
    )
    assert mixed.header["love"] == {2: -0.3}
    assert mixed.header["love_records"] == ((12, ("lovnr", "2", "-3D-1", "note")),)
    assert mixed.header["norm"] == "unnormalized"
    assert mixed.header["water_density"].magnitude == 1030
    assert mixed.units == ("m", "degrees")
    assert tuple(mixed.cs) == (
        ("ocs", 2, 0, "pro", "+001.234"),
        ("acs", 2, 1, "retro", "-001.234"),
        ("ccs", 2, 1, "pro", "001.234"),
    )
    assert tuple(mixed.amplitude_phase) == (
        ("oap", 2, 0, "pro", "+001.234"),
        ("aap", 2, 1, "retro", "-001.234"),
        ("cap", 2, 1, "pro", "001.234"),
    )
    cs = mixed.cs["ocs", 2, 0, "pro", "+001.234"]
    ap = mixed.amplitude_phase["oap", 2, 0, "pro", "+001.234"]
    assert cs["values"] == (1, -2) and cs["sigma"] == (3, 4)
    assert cs["location"] == 13 and cs["zonal"] and cs["raw"][-1] == "cs-comment"
    assert ap["location"] == 14 and ap["phase_token"] == "360.000"
    assert ap["amplitude"] == 0 and not ap["active_phase"] and ap["phase"] == 360
    assert ap["sigma"] == (0, 7) and ap["raw"][-1] == "ap-comment"
    assert mixed.amplitude_phase["aap", 2, 1, "retro", "-001.234"]["phase"] == -12.5
    assert [(i, record.raw) for i, record in mixed.opaque] == [
        (0, b"ocs preamble only\r\n"),
        (10, b"phase_units degrees (source evidence)\r\n"),
        (15, b"unknown\r\n"),
        (20, b"unknown\r\n"),
    ]


@pytest.mark.parametrize(
    "line",
    [
        b"ocs 2 0 pro +001.234 1 -2 3 4\n",
        b"oap 2 0 pro +001.234 0 360.000 0 7\n",
        b"cap 2 1 pro 002.234 -1 0 0 0\n",
    ],
)
def test_invalid_family(tmp_path, line):
    p = tmp_path / "field"
    p.write_bytes(RAW + line)
    with _record_index(p, **LIMITS) as index, pytest.raises(ValueError):
        _combined_tide_records(index, amplitude_unit="m", phase_unit="degrees")


def test_phase_units_not_inferred(tmp_path):
    p = tmp_path / "field"
    p.write_bytes(RAW)
    with _record_index(p, **LIMITS) as index:
        with pytest.raises(ValueError, match="unit declaration"):
            _combined_tide_records(index, amplitude_unit="m", phase_unit=None)
