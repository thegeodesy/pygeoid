import pytest
from thegeodesy import u

from pygeoid.io._grid_extent import _grid_extent


def test_centres():
    kw = dict(
        registration="centre",
        latitude_order="descending",
        endpoint="require-aligned",
        seam="drop",
        wrap="minus180",
        max_nodes=20,
        height=0 * u.m,
        block_size=2,
    )
    req, axes, blocks = _grid_extent(170, -170, -10, 10, 10, 10, **kw)
    assert req == (170, -170, -10, 10)
    assert axes.longitude.tolist() == [175, -175]
    assert axes.latitude.tolist() == [5, -5]
    assert [i for b in blocks for i in b["ids"]] == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        _grid_extent(170, -170, -10, 10, 7, 10, **kw)
    with pytest.raises(ValueError):
        _grid_extent(-181, -161, 0, 10, 10, 10, **kw)
    _, axes, _ = _grid_extent(350, 10, 0, 10, 10, 10, **kw)
    assert axes.longitude.tolist() == [-5, 5]
