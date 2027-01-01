import pytest

from pygeoid.io._segment_index import _segment_index


def test_touching():
    a = "gfct 2 1 1 0 20200229.0000 20200301.0000".split()
    b = "gfct 2 1 2 0 20200301.0000 20200302.0000".split()
    c = "trnd 2 1 3 0 20200301.0000 20200302.0000".split()
    result = _segment_index([(3, c), (1, b), (2, a)], errors="no", max_degree=2)
    windows = result[2, 1]
    assert len(windows) == 2 and windows[1][1]["trnd", None]["location"] == 3
    with pytest.raises(ValueError):
        _segment_index([(1, a), (2, a)], errors="no", max_degree=2)


def test_one_pass_and_gap():
    start = "gfct 1 0 3 0 20200101.0000 20200102.0000"
    end = "gfct 1 0 4 0 20200103.0000 20200104.0000"
    records = ((i, iter(raw.split())) for i, raw in enumerate((end, start)))
    result = _segment_index(records, errors="no", max_degree=1)
    assert [terms["gfct", None]["location"] for _, terms in result[1, 0]] == [1, 0]
    overlap = end.replace("20200103.0000", "20200101.2359")
    with pytest.raises(ValueError, match="Overlapping"):
        _segment_index(
            [(1, start.split()), (2, overlap.split())], errors="no", max_degree=1
        )
