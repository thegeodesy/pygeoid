import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from pygeoid.io._grid_axes import _grid_axes
from pygeoid.io._grid_nodes import _grid_nodes
from pygeoid.io._grid_results import _grid_results


def test_grid():
    a = _grid_axes(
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
    for size in (1, 2, 3):
        blocks = list(_grid_nodes(a, 2 * u.m, block_size=size))
        groups = [
            {
                "v": ObservationVector(
                    tuple(str(i) for i in b["ids"][::-1]),
                    Quantity.exact(b["ids"][::-1] * u.cm),
                )
            }
            for b in blocks
        ]
        rows = list(_grid_results(blocks, groups, quantities={"v": u.m}))
        assert [r[0]["physical_id"] for r in rows] == [0, 1, 0]
        assert [r[1][0].magnitude for r in rows] == [0, 0.01, 0.02]
    with pytest.raises(ValueError):
        list(_grid_results(blocks, [{}], quantities={"v": u.m}))

    with pytest.raises(ValueError, match="evaluation IDs"):
        list(_grid_results(blocks * 2, groups * 2, quantities={"v": u.m}))
