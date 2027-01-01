import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_records import _tide_records


def test_cs(tmp_path):
    lines = [
        "modelname Old",
        "begin_of_head",
        "product_type ocean_tides",
        "modelname X",
        "earth_gravity_constant 4e14",
        "radius 6e6",
        "max_degree 2",
        "errors calibrated",
        "end_of_head",
        "ocs 2 0 pro +001.234 1 2 3 4",
        "acs 2 0 retro -001.234 5 6 7 8",
        "ccs 2 0 pro +002.345 9 10 11 12",
        "oap 2 0 pro +001.234 1 2 3 4",
    ]
    p = tmp_path / "x"
    p.write_text("\n".join(lines))
    kw = dict(source_limit=1000, content_limit=1000, line_limit=100, index_limit=1000)
    with _record_index(p, **kw) as idx:
        h, cs, o = _tide_records(idx)
        assert h["declared"]["modelname"] == "X"
        assert len(cs) == 3
        record = cs["ocs", 2, 0, "pro", "+001.234"]
        assert (
            record["location"] == 9
            and record["zonal"]
            and record["errors"] == "calibrated"
        )
        assert record["values"] == (1, 2) and record["sigma"] == (3, 4)
        assert o[-1][1].raw.startswith(b"oap")
    p.write_text(p.read_text() + "\nend_of_head")
    with _record_index(p, **kw) as idx:
        with pytest.raises(ValueError):
            _tide_records(idx)
