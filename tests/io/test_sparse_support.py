import pytest

from pygeoid.io._record_index import _record_index
from pygeoid.io._sparse_support import _sparse_support


def test_sparse(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(
        b"max_degree 3\nend_of_head\ngfc 0 0 0D99999 -0\ngfc 2 0 1D99999 0\ngfc 2 2 1 0\ngfc 3 0 1 0\ngfc 3 0 1 0"
    )
    with _record_index(
        p, source_limit=1000, content_limit=1000, line_limit=100, index_limit=100
    ) as idx:
        r = _sparse_support(idx, degree=3, packed_limit=200)
        assert r["orders"] == ((1, 0), (0, None), (2, 2), (1, 0))
        assert r["zero"][0] and r["duplicates"] == ((6, 5, 6),)
        assert not r["first"][4]
        with pytest.raises(ValueError, match="budget"):
            _sparse_support(idx, degree=3, packed_limit=89)


def test_effective_degree_and_duplicate_validation(tmp_path):
    path = tmp_path / "gfc"
    options = dict(source_limit=512, content_limit=512, line_limit=100, index_limit=96)
    text = b"max_degree old\nbegin_of_head\nmax_degree 0\nend_of_head\ngfc 0 0 1 0"
    path.write_bytes(text)
    with _record_index(path, **options) as index:
        result = _sparse_support(index, degree=0, packed_limit=9)
        assert result["actual"] == 0 and result["orders"] == ((1, 0),)
    path.write_bytes(text + b"\ngfc 0 0 2")
    with _record_index(path, **options) as index:
        with pytest.raises(ValueError, match="lexeme"):
            _sparse_support(index, degree=0, packed_limit=33)
