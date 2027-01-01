import pytest

from pygeoid.io._constituent_pairs import _constituent_pairs


def test_pairs():
    rows = [
        (1, "ocs 2 0 pro +0135.655 -1D-4 2 0 1".split()),
        (2, "ocs 2 0 retro +0135.655 1 2 3 4".split()),
        (3, "acs 2 0 pro +135.655 1 2 3 4".split()),
    ]
    out = _constituent_pairs(rows, errors="formal", max_degree=2)
    assert len(out) == 3
    v = out[("ocs", 2, 0, "pro", "+0135.655")]
    assert v["values"] == (-0.0001, 2) and v["zonal"] and v["location"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        _constituent_pairs(rows + rows[:1], errors="formal", max_degree=2)
    with pytest.raises(ValueError, match="7:"):
        _constituent_pairs(
            [(7, "ocs 2 3 pro xyz 1 0".split())], errors="no", max_degree=2
        )


def test_ocean_row_lexemes_and_comment():
    tokens = "ccs 1 0 retro -0135.6552 0.1 0.2 0 1 comment".split()
    result = _constituent_pairs([(9, tokens)], errors="calibrated", max_degree=1)
    values = result["ccs", 1, 0, "retro", "-0135.6552"]
    assert values["values"] == (0.1, 0.2)
    assert values["sigma"] == (0, 1)
    assert values["raw"] == tuple(tokens)
    with pytest.raises(ValueError):
        _constituent_pairs([(9, tokens[:-1])], errors="calibrated", max_degree=True)
