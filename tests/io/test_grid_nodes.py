import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._grid_axes import _grid_axes
from pygeoid.io._grid_nodes import _grid_nodes


def test_blocks():
    axes = _grid_axes(
        170,
        -170,
        89.5,
        90,
        10,
        0.5,
        latitude_order="descending",
        endpoint="require-aligned",
        seam="keep",
        wrap="minus180",
        max_nodes=10,
    )
    blocks = list(
        _grid_nodes(
            axes,
            2 * u.m,
            block_size=4,
            mask=np.array([[False, True, False], [False] * 3]),
        )
    )
    np.testing.assert_array_equal(
        np.concatenate([b["ids"] for b in blocks]), np.arange(6)
    )
    np.testing.assert_array_equal(
        blocks[0]["unwrapped"].magnitude, [170, 180, 190, 170]
    )
    assert len(blocks[-1]["ids"]) == 2
    assert blocks[0]["missing"].tolist() == [False, True, False, False]
    axes = _grid_axes(
        0,
        360,
        0,
        0,
        180,
        1,
        latitude_order="ascending",
        endpoint="inclusive",
        seam="keep",
        wrap="none",
        max_nodes=10,
    )
    b = list(_grid_nodes(axes, 0 * u.m, block_size=10))[0]
    assert b["physical_id"].tolist() == [0, 1, 0]
    with pytest.raises(ValueError):
        list(_grid_nodes(axes, 0 * u.m, block_size=0))


def test_fractional_west_endpoint():
    axes = _grid_axes(
        180.1,
        -179.7,
        0,
        0,
        0.1,
        1,
        latitude_order="ascending",
        endpoint="require-aligned",
        seam="keep",
        wrap="minus180",
        max_nodes=10,
    )
    b = next(_grid_nodes(axes, 0 * u.m, block_size=3))
    np.testing.assert_array_equal(b["unwrapped"].magnitude[[0, -1]], [180.1, 180.3])
