from datetime import datetime

import pytest

from pygeoid.io import read_icgem
from pygeoid.io._record_index import _record_index
from pygeoid.io._segmented_tokens import _segmented_tokens
from pygeoid.io._temporal_source import _temporal_source

HEADER = """format icgem2.0
product_type gravity_field
modelname X
earth_gravity_constant 4e14
radius 6e6
errors calibrated_and_formal
max_degree 2
end_of_head
"""
ROWS = """gfc 0 0 1 0 0 0 0 0
gfct 2 1 5 -6 1 2 3 4 20200301.0000 20200302.0000 base two
# preserved
asin 2 1 9 10 1 2 3 4 20200301.0000 20200302.0000 1.00D+0 periodic
gfct 2 1 3 4 1 2 3 4 20200229.0000 20200301.0000 base one
trnd 2 1 7 8 1 2 3 4 20200301.0000 20200302.0000 drift
"""


def decode(path):
    with _record_index(
        path, source_limit=2000, content_limit=2000, line_limit=200, index_limit=1000
    ) as index:
        return _temporal_source(index)


def test_version_two(tmp_path):
    path = tmp_path / "f.gfc"
    raw = (HEADER + ROWS).encode()
    path.write_bytes(raw)
    h, s, t, o = decode(path)
    assert h[b"format"] == "icgem2.0"
    assert s[0, 0][2] == (1, 0, 0, 0, 0, 0)
    w = t[2, 1]
    assert [span for span, _ in w] == [
        ("20200229.0000", "20200301.0000"),
        ("20200301.0000", "20200302.0000"),
    ]
    one, two = w[0][1], w[1][1]
    assert one["gfct", None]["values"][:2] == (3, 4)
    periodic = two["asin", 1.0]
    assert periodic["origin"].civil == datetime(2020, 3, 1)
    assert periodic["window"][1].civil == datetime(2020, 3, 2)
    assert periodic["raw_period"] == "1.00D+0"
    assert periodic["comments"] == ("periodic",)
    assert periodic["errors"] == {"calibrated": (1, 2), "formal": (3, 4)}
    assert (
        periodic["record"].raw == raw[periodic["record"].start : periodic["record"].end]
    )
    assert periodic["location"] == 11
    assert any(rec.raw == b"# preserved\n" for _, rec in o)
    rows = [
        (term["location"], term["raw"]) for _, terms in w for term in terms.values()
    ]
    for instant, expected in (
        ("20200229.0000", (3, 4)),
        ("20200301.0000", (5, -6)),
        ("20200302.0000", None),
    ):
        selected = _segmented_tokens(
            rows, errors="calibrated_and_formal", max_degree=2, instant=instant
        )[2, 1]
        assert (selected["gfct", None]["values"][:2] if selected else None) == expected
    with pytest.raises(ValueError):
        read_icgem(path)


@pytest.mark.parametrize(
    "before,after",
    [
        ("20200229.0000 20200301.0000", "20200229.0000 20200301.0001"),
        ("20200301.0000 20200302.0000 drift", "20200301.0001 20200302.0000 drift"),
        ("20200301.0000 20200302.0000 1.00D+0", "20200301 20200302 1.00D+0"),
        ("errors calibrated_and_formal", "errors formal"),
        ("format icgem2.0", "format icgem1.0"),
        ("trnd 2 1", "dot 2 1"),
        ("gfc 0 0", "gfc 2 1"),
    ],
)
def test_invalid(tmp_path, before, after):
    path = tmp_path / "bad"
    path.write_text((HEADER + ROWS).replace(before, after))
    with pytest.raises(ValueError):
        decode(path)


@pytest.mark.parametrize(
    "layout, numbers, expected",
    [
        ("no", "", {}),
        ("formal", " 1 2", {"formal": (1, 2)}),
        ("calibrated", " 3 4", {"calibrated": (3, 4)}),
    ],
)
def test_other_error_layouts(tmp_path, layout, numbers, expected):
    path = tmp_path / "layout"
    path.write_text(
        f"format icgem2.0\nerrors {layout}\nmax_degree 1\nend_of_head\n"
        f"gfct 1 1 2 3{numbers} 20200101.0000 20200102.0000 comment\n"
    )
    _, _, terms, _ = decode(path)
    base = terms[1, 1][0][1]["gfct", None]
    assert base["errors"] == expected
    assert base["comments"] == ("comment",)


def test_explicit_version_two_static_support(tmp_path):
    path = tmp_path / "field.gfc"
    raw = HEADER + "gfc 0 0 1 0 0 0 0 0\n"
    path.write_text(raw)
    _, static, grouped, _ = decode(path)
    assert set(static) == {(0, 0)} and grouped == {}
    for line in ["format icgem1.0", "errors no", "GFC 2 1 1 0", "end_of_head"]:
        path.write_text(raw + line + "\n")
        with pytest.raises(ValueError):
            decode(path)
