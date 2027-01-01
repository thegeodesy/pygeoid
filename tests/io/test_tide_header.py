import pytest
from thegeodesy import u

from pygeoid.io._tide_header import _tide_header


def test_header():
    rows = [
        x.split()
        for x in [
            "product_type ocean_tides",
            "modelname X",
            "earth_gravity_constant 4D14",
            "radius 6D6",
            "max_degree 3",
            "errors formal",
        ]
    ]
    love = [["lovnr", "0", "0"], ["lovnr", "2", "-.3"]]
    result = _tide_header(rows, love)
    assert result["water_density"].m_as(u.kg / u.m**3) == 1025
    assert "water_density" not in result["declared"]
    assert result["love"] == {0: 0, 2: -0.3}
    assert (
        _tide_header(
            rows + [["water_density", "1000"], ["norm", "unnormalized"]], love
        )["norm"]
        == "unnormalized"
    )
    for r in (
        rows[:-1],
        rows + [rows[0]],
        rows + [["unknown", "1"]],
        rows + [["water_density", "nan"]],
    ):
        with pytest.raises(ValueError):
            _tide_header(r, love)
    with pytest.raises(ValueError, match="repeated"):
        _tide_header(rows, love + love[:1])


def test_declared_name_and_love_comment():
    rows = [
        line.split()
        for line in [
            "product_type ocean_tides",
            "modelname T",
            "earth_gravity_constant 4e14",
            "radius 6e6",
            "max_degree 2",
            "errors no",
        ]
    ]
    item = _tide_header(rows, [["lovnr", "2", "0.3", "comment"]])
    assert item["love"] == {2: 0.3}
    with pytest.raises(ValueError):
        _tide_header(rows + [["modelname", ""]], [])
    rows[1][1] = " "
    with pytest.raises(ValueError):
        _tide_header(rows, [])
