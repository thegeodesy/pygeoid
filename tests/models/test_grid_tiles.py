"""Stable original node identities under bounded strip partitioning."""

from types import SimpleNamespace

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._grid_request import GridRequest
from pygeoid.models._grid_tiles import _grid_tiles


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_final_partial_strip_and_coincident_nodes(order):
    # Five longitude columns include the repeated full-circle seam, five
    # latitude rows contain both poles. Eleven sites can fit two rows.
    request = GridRequest(
        west=0,
        east=360,
        south=-90,
        north=90,
        step=(90, 45),
        latitude_order=order,
        seam="keep",
        wrap="minus180",
    )
    result = tuple(_grid_tiles(request, max_sites=11))
    assert [t.rows for t in result] == [slice(0, 2), slice(2, 4), slice(4, 5)]
    assert [list(t.ids) for t in result] == [
        list(range(10)),
        list(range(10, 20)),
        list(range(20, 25)),
    ]
    assert all(len(t.ids) <= 11 for t in result)
    # Independent flattened coordinate oracle: do not collapse poles or seam.
    lon = [0, 90, -180, -90, 0]
    lat = [-90, -45, 0, 45, 90] if order == "ascending" else [90, 45, 0, -45, -90]
    expected = [(5 * i + j, y, x) for i, y in enumerate(lat) for j, x in enumerate(lon)]
    actual = [
        (identity, request.latitude[i], request.longitude[j])
        for t in result
        for identity in t.ids
        for i, j in [divmod(identity, 5)]
    ]
    assert actual == expected
    assert len({identity for identity, _, _ in actual}) == 25
    # Existing geometry's own block sampler retains the same node IDs.
    blocks = tuple(request.blocks(0 * u.m, block_size=7))
    np.testing.assert_array_equal(
        np.concatenate([b["ids"] for b in blocks]),
        [identity for t in result for identity in t.ids],
    )
    np.testing.assert_array_equal(request.longitude, lon)
    np.testing.assert_array_equal(request.latitude, lat)


def test_boundary_budgets_and_crossing():
    request = GridRequest(
        west=170,
        east=-170,
        south=0,
        north=1,
        step=(10, 1),
        latitude_order="ascending",
        wrap="minus180",
    )
    assert request.longitude.tolist() == [170, -180, -170]
    one = tuple(_grid_tiles(request, max_sites=3))
    assert [t.rows for t in one] == [slice(0, 1), slice(1, 2)]
    assert [list(t.ids) for t in one] == [[0, 1, 2], [3, 4, 5]]
    all_nodes = tuple(_grid_tiles(request, max_sites=20))
    assert len(all_nodes) == 1 and all_nodes[0].rows == slice(0, 2)
    assert list(all_nodes[0].ids) == list(range(6))
    for bad in (2, 0, -1, True, 3.0):
        with pytest.raises(ValueError, match="Site budget"):
            _grid_tiles(request, max_sites=bad)


@pytest.mark.parametrize(
    "latitude,longitude",
    [
        ([], [0]),
        ([0], []),
        ([[0]], [0]),
        ([np.nan], [0]),
        ([91], [0]),
        ([0], [np.inf]),
        ([0], ["0"]),
        (np.ma.array([0]), [0]),
        ([0] * u.deg, [0]),
    ],
)
def test_invalid_axes(latitude, longitude):
    with pytest.raises(ValueError):
        _grid_tiles(
            SimpleNamespace(latitude=latitude, longitude=longitude), max_sites=5
        )
    with pytest.raises(TypeError):
        _grid_tiles(None, max_sites=5)
