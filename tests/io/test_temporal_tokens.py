import pytest

from pygeoid.io._temporal_tokens import _temporal_tokens


@pytest.mark.parametrize("kind", ["gfct", "trnd", "dot", "asin", "acos"])
@pytest.mark.parametrize(
    "layout,count",
    [("no", 0), ("formal", 2), ("calibrated", 2), ("calibrated_and_formal", 4)],
)
def test_terms(kind, layout, count):
    fields = [kind, "02", "01", "-1D-3", "0", *["1", "2", "3", "4"][:count]]
    if kind == "gfct":
        fields += ["20240229"]
    elif kind in ("asin", "acos"):
        fields += ["0.5"]
    result = _temporal_tokens(fields, errors=layout, max_degree=2, location=17)
    assert result["raw"] == tuple(fields) and result["location"] == 17
    assert result["C"] == -0.001 and result["order"] == 1
    if kind == "gfct":
        assert result["date"].raw == "20240229"
    if kind in ("asin", "acos"):
        assert result["period"] == 0.5


@pytest.mark.parametrize(
    "raw",
    ["gfct 1 0 1 0 20240101.0000", "acos 1 0 1 0 -1", "trnd 0 1 1 0", "dot 0 0 1 1"],
)
def test_invalid(raw):
    with pytest.raises(ValueError, match="8:"):
        _temporal_tokens(raw.split(), errors="no", max_degree=2, location=8)


def test_temporal_degree_limit_and_zonal_error():
    tokens = "gfct 2 0 1 0 0 1 3 4 20240229 17".split()

    def read(degree):
        return _temporal_tokens(
            tokens, errors="calibrated_and_formal", max_degree=degree, location=9
        )

    result = read(2)
    assert result["errors"] == {"calibrated": (0, 1), "formal": (3, 4)}
    assert result["raw"][-1] == "17"
    with pytest.raises(ValueError):
        read(float("nan"))
