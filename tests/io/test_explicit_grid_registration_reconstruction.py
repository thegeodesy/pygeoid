from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._grid_axes import _GridAxes
from pygeoid.io._grid_extent import _grid_extent


@pytest.mark.parametrize("order", ["ascending", "descending"])
@pytest.mark.parametrize("registration", ["node", "centre"])
def test_round_trip(order, registration):
    centre = registration == "centre"
    bounds = (170, -170, -6, 6)
    lon = [172.5, 177.5, -177.5, -172.5] if centre else [170, 175, -180, -175, -170]
    unwrapped = [172.5, 177.5, 182.5, 187.5] if centre else [170, 175, 180, 185, 190]
    lat = [-4.5, -1.5, 1.5, 4.5] if centre else [-6, -3, 0, 3, 6]
    sampled = (unwrapped[0], unwrapped[-1], lat[0], lat[-1])
    if order == "descending":
        lat.reverse()
    stored = _GridAxes(bounds, np.array(lon), np.array(lat), sampled)
    kw = dict(
        registration=registration,
        latitude_order=order,
        endpoint="require-aligned",
        seam="drop",
        wrap="minus180",
        max_nodes=100,
        height=0 * u.m,
        block_size=3,
    )
    req, axes, blocks = _grid_extent(*bounds, 5, 3, stored_axes=stored, **kw)
    assert req == stored.requested
    assert axes.sampled_unwrapped == stored.sampled_unwrapped
    np.testing.assert_array_equal(axes.longitude, stored.longitude)
    np.testing.assert_array_equal(axes.latitude, stored.latitude)
    blocks = tuple(blocks)
    np.testing.assert_array_equal(
        np.concatenate([b["longitude"].m_as(u.deg) for b in blocks]), lon * len(lat)
    )
    np.testing.assert_array_equal(
        np.concatenate([b["unwrapped"].m_as(u.deg) for b in blocks]),
        unwrapped * len(lat),
    )
    for invalid in (
        replace(stored, requested=(170, -170, -6, 7)),
        replace(stored, sampled_unwrapped=(sampled[0], sampled[1] - 360, *sampled[2:])),
        replace(stored, longitude=np.array(unwrapped)),
        replace(stored, latitude=stored.latitude * u.rad),
        replace(stored, latitude=stored.latitude[::-1]),
        replace(
            stored,
            longitude=np.ma.array(
                stored.longitude, mask=[True] + [False] * (len(lon) - 1)
            ),
        ),
    ):
        with pytest.raises(ValueError):
            _grid_extent(*bounds, 5, 3, stored_axes=invalid, **kw)

    with pytest.raises(ValueError):
        _grid_extent(
            *bounds,
            5,
            3,
            stored_axes=stored,
            **(kw | {"registration": "node" if centre else "centre"}),
        )


@pytest.mark.parametrize("seam", ["keep", "drop"])
def test_seam(seam):
    bounds = (-180, 180, 0, 0)
    lon = [-180, -90, 0, 90] + ([-180] if seam == "keep" else [])
    stored = _GridAxes(
        bounds,
        np.array(lon),
        np.array([0]),
        (-180, 180 if seam == "keep" else 90, 0, 0),
    )
    kw = dict(
        registration="node",
        latitude_order="ascending",
        endpoint="inclusive",
        seam=seam,
        wrap="minus180",
        max_nodes=10,
        height=0 * u.m,
        block_size=2,
    )
    _, _, blocks = _grid_extent(*bounds, 90, 1, stored_axes=stored, **kw)
    physical = [i for b in blocks for i in b["physical_id"]]
    assert physical == [0, 1, 2, 3] + ([0] if seam == "keep" else [])
    other = replace(
        stored, longitude=np.array(lon[:-1] if seam == "keep" else lon + [-180])
    )
    with pytest.raises(ValueError):
        _grid_extent(*bounds, 90, 1, stored_axes=other, **kw)
