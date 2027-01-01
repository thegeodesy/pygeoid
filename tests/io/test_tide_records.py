import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._tide_records import _tide_records


def test_stream(tmp_path):
    p = tmp_path / "x"
    p.write_text(
        "modelname X\nproduct_type ocean_tides\nearth_gravity_constant 4e14\nradius 6e6\nmax_degree 2\nerrors no\nunknown xyz\nend_of_head\nlovnr 2 -0.3\nlovnr 0 0\nocs 2 1 pro 001.002 1 2\noap 2 1 pro 001.002 3 4"
    )
    kw = dict(source_limit=1000, content_limit=1000, line_limit=100, index_limit=200)
    with _record_index(p, **kw) as idx:
        h, c, unknown = _tide_records(idx)
        assert h["water_density"].magnitude == 1025 and h["love"] == {2: -0.3, 0: 0}
        assert c[("ocs", 2, 1, "pro", "001.002")]["values"] == (1, 2)
        assert unknown[-1][1].raw.startswith(b"oap")
    p.write_text(p.read_text() + "\nocs 2 1 pro 001.002 1 2")
    with _record_index(p, **kw) as idx:
        with pytest.raises(ValueError):
            _tide_records(idx)


def test_inspection_only(tmp_path):
    from pygeoid.io._record_index import _section_records

    p = tmp_path / "tide"
    p.write_bytes(
        b"modelname X\nproduct_type ocean_tides\nearth_gravity_constant 4e14\n"
        b"radius 6e6\nmax_degree 2\nerrors formal\nwater_density 1030\n"
        b"end_of_head\nlovnr 2 -3D-1 note\ncap 2 1 retro -001.002 0 360 1 2"
    )
    with _record_index(
        p, source_limit=512, content_limit=512, line_limit=100, index_limit=128
    ) as index:
        h, _, unknown = _tide_records(index)
        assert h["water_density"].magnitude == 1030
        assert h["love_records"] == ((8, ("lovnr", "2", "-3D-1", "note")),)
        assert unknown[0][0] == 9
        assert [key for _, _, key, _ in _section_records(index, section="record")] == [
            b"lovnr",
            b"cap",
        ]
        with pytest.raises(NotImplementedError, match="inspection"):
            _tide_records(index, convert=True)
