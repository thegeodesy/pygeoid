from dataclasses import FrozenInstanceError
from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._grid_extent import _grid_extent
from pygeoid.io._grid_request import GridRequest


def test_versioned_default_global_grid():
    request = GridRequest(latitude_order="ascending")
    assert request.version == 1
    assert request.requested == (0, 360, -90, 90)
    assert request.spacing == (1, 1)
    assert request.endpoint == "require-aligned"
    assert request.registration == "node" and request.seam == "keep"
    np.testing.assert_array_equal(request.longitude, np.arange(361))
    np.testing.assert_array_equal(request.latitude, np.arange(-90, 91))
    assert request.sampled_unwrapped == (0, 360, -90, 90)
    assert request.latitude.size * request.longitude.size == 65341
    block = next(request.blocks(2 * u.m, block_size=361))
    assert block["ids"].tolist() == list(range(361))
    assert block["physical_id"][0] == block["physical_id"][-1]
    assert block["unwrapped"].m_as(u.deg)[-1] == 360
    assert np.all(block["height"].m_as(u.m) == 2)
    with pytest.raises(FrozenInstanceError):
        request.endpoint = "exclusive"
    with pytest.raises(ValueError):
        request.longitude.setflags(write=True)


def test_wrapped_crossing_and_descending_grid_blocks():
    request = GridRequest(
        west=170,
        east=-170,
        south=-6,
        north=6,
        step=(5, 3),
        latitude_order="descending",
        registration="centre",
        seam="drop",
        wrap="minus180",
    )
    assert request.requested == (170, -170, -6, 6)
    assert request.sampled_unwrapped == (172.5, 187.5, -4.5, 4.5)
    np.testing.assert_array_equal(request.longitude, [172.5, 177.5, -177.5, -172.5])
    np.testing.assert_array_equal(request.latitude, [4.5, 1.5, -1.5, -4.5])
    mask = np.zeros((4, 4), dtype=bool)
    mask[-1, -1] = True
    blocks = tuple(request.blocks(1 * u.km, block_size=5, mask=mask))
    assert [i for b in blocks for i in b["ids"]] == list(range(16))
    assert (
        np.concatenate([b["unwrapped"].m_as(u.deg) for b in blocks]).tolist()
        == [172.5, 177.5, 182.5, 187.5] * 4
    )
    assert np.concatenate([b["missing"] for b in blocks]).tolist() == [False] * 15 + [
        True
    ]
    assert all(np.all(b["height"].m_as(u.m) == 1000) for b in blocks)
    old_bounds, old_axes, old_blocks = _grid_extent(
        *request.requested,
        *request.spacing,
        registration=request.registration,
        latitude_order=request.latitude_order,
        endpoint=request.endpoint,
        seam=request.seam,
        wrap=request.wrap,
        max_nodes=request.max_nodes,
        height=1 * u.km,
        block_size=5,
        mask=mask,
    )
    assert old_bounds == request.requested
    np.testing.assert_array_equal(old_axes.longitude, request.longitude)
    np.testing.assert_array_equal(old_axes.latitude, request.latitude)
    assert [i for b in old_blocks for i in b["ids"]] == list(range(16))


@pytest.mark.parametrize(
    "endpoint,expected",
    [
        ("inclusive", [0.1, 0.4, 0.7, 1.0]),
        ("exclusive", [0.1, 0.4, 0.7, 1.0]),
    ],
)
def test_fractional_nondividing_steps(endpoint, expected):
    # Independent rational node progression, not floating increments.
    r = GridRequest(
        west="0.1",
        east="1.1",
        south=0,
        north=1,
        step=("0.3", 1),
        latitude_order="ascending",
        endpoint=endpoint,
    )
    independent = [float(Fraction(1, 10) + i * Fraction(3, 10)) for i in range(4)]
    assert independent == expected
    np.testing.assert_array_equal(r.longitude, independent)
    assert r.requested == ("0.1", "1.1", 0, 1)
    assert r.spacing == ("0.3", 1)
    assert r.sampled_unwrapped == (0.1, 1.0, 0, 1 if endpoint == "inclusive" else 0)


def test_exclusive_aligned_and_dropped_seam():
    r = GridRequest(
        west=0,
        east=360,
        south=0,
        north=0,
        step=90,
        latitude_order="ascending",
        seam="drop",
    )
    np.testing.assert_array_equal(r.longitude, [0, 90, 180, 270])
    assert r.sampled_unwrapped == (0, 270, 0, 0)
    q = GridRequest(
        west=0,
        east=360,
        south=0,
        north=90,
        step=90,
        latitude_order="ascending",
        endpoint="exclusive",
    )
    np.testing.assert_array_equal(q.longitude, [0, 90, 180, 270])
    np.testing.assert_array_equal(q.latitude, [0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"west": 170, "east": -170},  # wrapping not inferred
        {"west": "0.1", "east": "1.1", "step": "0.3"},  # unaligned
        {"version": True},
        {"version": 2},
        {"step": 0},
        {"north": 91},
        {"max_nodes": 100},
        {"registration": "centre"},  # seam must be explicit
        {"latitude_order": "unknown"},
        {"endpoint": "guess"},
        {"step": (1, 2, 3)},
    ],
)
def test_reject_unsupported_or_ambiguous_requests(kwargs):
    with pytest.raises(ValueError):
        GridRequest(**({"latitude_order": "ascending"} | kwargs))


def test_order_is_explicit():
    with pytest.raises(TypeError):
        GridRequest()


@pytest.mark.parametrize(
    "override",
    [dict(west=np.array(0)), dict(step=(np.array(1), 1)), dict(seam=np.array("keep"))],
)
def test_reject_mutable_request_metadata(override):
    with pytest.raises(ValueError):
        GridRequest(latitude_order="ascending", **override)
