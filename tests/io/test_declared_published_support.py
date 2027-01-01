import pytest

from pygeoid.io._published_support import _published_support
from pygeoid.io._record_index import _record_index


def test_support(tmp_path):
    path = tmp_path / "records"
    path.write_text(
        "max_degree 2\nend_of_head\ngfc 0 0 1 0\ngfc 1 0 0 0\ngfc 1 1 0 0\ngfc 2 0 2 0\n"
    )
    with _record_index(
        path, source_limit=1000, content_limit=1000, line_limit=100, index_limit=1000
    ) as idx:
        kw = dict(degree=2, packed_limit=54, absent_ranges=[(2, 1, 2)])
        result, excluded = _published_support(idx, **kw)
        assert list(result["first"]) == [3, 4, 5, 6, 0, 0]
        assert list(result["zero"]) == [0, 1, 1, 0, 0, 0]
        assert result["actual"] == 2 and excluded == ((2, 1, 2),)
        for change in (
            dict(absent_ranges=[]),
            dict(absent_ranges=[(2, 0, 2)]),
            dict(absent_ranges=[(2, 1, 2), (2, 2, 2)]),
            dict(packed_limit=53),
        ):
            with pytest.raises(ValueError):
                _published_support(idx, **(kw | change))
