from decimal import Decimal

import pytest

from pygeoid.io._constituent_output import _constituent_output
from pygeoid.io._polar_records import _polar_records
from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_records import _tide_records


@pytest.mark.parametrize("errors", ["no", "formal"])
def test_signed_mixed_family_token_round_trip(tmp_path, errors):
    lines = [
        "ocs 002 00 pro -001.0020 -1D-4 2D-4",
        "oap 002 00 pro -001.0020 0 360",
        "acs 002 01 retro +001.0020 3 4",
        "aap 002 01 retro +001.0020 5 -90",
    ]
    extra = " 0.1 0.02" if errors == "formal" else ""
    records = [(line + extra).split() for line in lines]
    emitted = [_constituent_output(t, errors=errors, max_degree=2) for t in records]
    for line, tokens in zip(emitted, records, strict=True):
        independent = line.split()
        assert independent == tokens
        assert Decimal(independent[5].replace("D", "E")) == Decimal(
            tokens[5].replace("D", "E")
        )
    raw = (
        f"modelname X\nproduct_type ocean_tides\nearth_gravity_constant 4e14\n"
        f"radius 6e6\nmax_degree 2\nerrors {errors}\nend_of_head\n"
        + "".join(emitted)
        + "unknown   record\n"
    )
    path = tmp_path / "mixed"
    path.write_text(raw)
    kw = dict(source_limit=1024, content_limit=1024, line_limit=100, index_limit=1024)
    with _record_index(path, **kw) as idx:
        _, cs, unknown = _tide_records(idx)
        _, ap, opaque, units = _polar_records(
            idx, amplitude_unit="declared", phase_unit="degree"
        )
        assert cs["ocs", 2, 0, "pro", "-001.0020"]["values"] == (-1e-4, 2e-4)
        assert cs["ocs", 2, 0, "pro", "-001.0020"]["zonal"]
        assert ap["oap", 2, 0, "pro", "-001.0020"]["phase_token"] == "360"
        assert not ap["oap", 2, 0, "pro", "-001.0020"]["active_phase"]
        expected = (0.1, 0.02) if errors == "formal" else None
        assert cs["acs", 2, 1, "retro", "+001.0020"]["sigma"] == expected
        assert ap["aap", 2, 1, "retro", "+001.0020"]["sigma"] == expected
        assert len(cs) == len(ap) == 2 and units == ("declared", "degree")
        assert unknown[-1][1].raw == opaque[-1][1].raw == b"unknown   record\n"
    assert path.read_text() == raw
