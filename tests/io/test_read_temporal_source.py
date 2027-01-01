import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_source import _temporal_source


@pytest.mark.parametrize(
    "layout,extra",
    [
        ("no", ""),
        ("formal", " 1 2"),
        ("calibrated", " 1 2"),
        ("calibrated_and_formal", " 1 2 3 4"),
    ],
)
def test_source(tmp_path, layout, extra):
    p = tmp_path / "f"
    p.write_text(
        f"format icgem1.0\nerrors {layout}\nmax_degree 2\nend_of_head\n"
        f"gfc 0 0 1 0{extra}\ntrnd 2 1 3 4{extra}\n"
        f"gfct 2 1 1 2{extra} 20200229 comment\n"
    )
    kw = dict(source_limit=1000, content_limit=1000, line_limit=100, index_limit=1000)
    with _record_index(p, **kw) as index:
        h, s, t, o = _temporal_source(index)
        assert s[0, 0][0] == 4
        assert t[2, 1]["trnd", None]["location"] == 5
        assert t[2, 1]["gfct", None]["date"].raw == "20200229"
    p.write_text(p.read_text().replace("gfct 2 1", "gfct 2 2"))
    with _record_index(p, **kw) as index:
        with pytest.raises(ValueError):
            _temporal_source(index)


@pytest.mark.parametrize(
    "fault", ["missing maximum", "missing end", "wrong product", "wrong version"]
)
def test_reject_invalid_header(tmp_path, fault):
    lines = ["errors no", "max_degree 1", "end_of_head", "gfc 0 0 1 0"]
    if fault == "missing maximum":
        lines.pop(1)
    if fault == "missing end":
        lines.pop(2)
    if fault == "wrong product":
        lines.insert(0, "product_type ocean_tides")
    if fault == "wrong version":
        lines = ["format icgem2.0", *lines[:3]]
    p = tmp_path / "bad"
    p.write_text("\n".join(lines))
    with _record_index(
        p, source_limit=500, content_limit=500, line_limit=100, index_limit=500
    ) as index:
        with pytest.raises(ValueError):
            _temporal_source(index)
