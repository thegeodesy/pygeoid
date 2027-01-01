import pytest

from pygeoid.io._polar_records import _polar_records
from pygeoid.io._record_index import _record_index


@pytest.mark.parametrize("duplicate", [False, True])
def test_ap(tmp_path, duplicate):
    path = tmp_path / "x"
    lines = [
        "product_type ocean_tides",
        "modelname X",
        "earth_gravity_constant 4e14",
        "radius 6e6",
        "max_degree 2",
        "errors no",
        "end_of_head",
        "oap 2 1 pro +135.655 0 360.0",
        "aap 2 1 retro -135.655 2 0",
        "cap 2 1 pro 001.111 3 90",
        "opaque",
    ]
    if duplicate:
        lines.append(lines[7])
    path.write_text("\n".join(lines))
    with _record_index(
        path, source_limit=1000, content_limit=1000, line_limit=100, index_limit=1000
    ) as idx:
        if duplicate:
            with pytest.raises(ValueError, match="Duplicate"):
                _polar_records(idx, amplitude_unit="source", phase_unit="degree")
        else:
            _, a, opaque, units = _polar_records(
                idx, amplitude_unit="source", phase_unit="degree"
            )
            assert len(a) == 3 and units == ("source", "degree")
            assert a["oap", 2, 1, "pro", "+135.655"]["phase_token"] == "360.0"
            assert not a["oap", 2, 1, "pro", "+135.655"]["active_phase"]
            assert opaque[-1][1].raw == b"opaque"


def test_uninterpreted_cs(tmp_path):
    p = tmp_path / "mixed"
    p.write_bytes(
        b"product_type ocean_tides\nmodelname X\nearth_gravity_constant 4e14\n"
        b"radius 6e6\nmax_degree 2\nerrors formal\nend_of_head\n"
        b"oap 2 1 retro -123.456 0 000.010 0 1\n"
        b"ocs extension only\nunknown\r\n"
    )
    with _record_index(
        p, source_limit=1000, content_limit=1000, line_limit=100, index_limit=1000
    ) as index:
        _, records, opaque, _ = _polar_records(
            index, amplitude_unit="m", phase_unit="degree"
        )
        assert records["oap", 2, 1, "retro", "-123.456"]["phase_token"] == "000.010"
        assert [r.raw for i, r in opaque][-2:] == [
            b"ocs extension only\n",
            b"unknown\r\n",
        ]
