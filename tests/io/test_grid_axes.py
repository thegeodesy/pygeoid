import numpy as np
import pytest

from pygeoid.io._grid_axes import _grid_axes

OPTIONS = dict(
    latitude_order="ascending",
    endpoint="inclusive",
    seam="drop",
    wrap="none",
    max_nodes=100000,
)


def test_global():
    a = _grid_axes(-180, 180, -90, 90, 1, 1, **OPTIONS)
    assert a.requested == (-180, 180, -90, 90)
    assert a.sampled_unwrapped == (-180, 179, -90, 90)
    np.testing.assert_array_equal(a.longitude, np.arange(-180, 180))
    np.testing.assert_array_equal(a.latitude, np.arange(-90, 91))
    b = _grid_axes(
        -180,
        180,
        -90,
        90,
        1,
        1,
        **(OPTIONS | dict(seam="keep", latitude_order="descending")),
    )
    assert len(b.longitude) == 361 and b.longitude[-1] == 180 and b.latitude[0] == 90


def test_fractional_and_crossing():
    a = _grid_axes(
        179.875,
        -179.375,
        -1,
        1,
        0.25,
        0.6,
        **(OPTIONS | dict(wrap="cross-antimeridian")),
    )
    np.testing.assert_array_equal(a.longitude, [179.875, 180.125, 180.375, 180.625])
    np.testing.assert_array_equal(a.latitude, [-1, -0.4, 0.2, 0.8])
    assert a.sampled_unwrapped == (179.875, 180.625, -1, 0.8)
    b = _grid_axes(
        179.875, -179.375, -1, 1, 0.25, 0.6, **(OPTIONS | dict(wrap="minus180"))
    )
    np.testing.assert_array_equal(b.longitude, [179.875, -179.875, -179.625, -179.375])
    c = _grid_axes(0, 1, 0, 1, 0.25, 0.25, **(OPTIONS | dict(endpoint="exclusive")))
    np.testing.assert_array_equal(c.longitude, [0, 0.25, 0.5, 0.75])


@pytest.mark.parametrize(
    "limits,opts",
    [
        ((0, 1, 0, 1, 0.3, 0.3), dict(endpoint="require-aligned")),
        ((0, 1, 0, 1, 0, 0.3), {}),
        ((170, -170, 0, 1, 1, 1), {}),
        ((0, 360, -90, 90, 0.000001, 0.000001), {}),
        ((0, 1, -91, 0, 1, 1), {}),
        ((0, 1, 0, 1, 1, 1), dict(seam="maybe")),
    ],
)
def test_invalid(limits, opts):
    with pytest.raises(ValueError):
        _grid_axes(*limits, **(OPTIONS | opts))


def test_distinct_nodes_must_survive_conversion():
    with pytest.raises(ValueError, match="precision"):
        _grid_axes("170", "170.000000000000002", 0, 1, "1e-15", 1, **OPTIONS)


def test_decimal_steps_only():
    with pytest.raises(ValueError):
        _grid_axes(0, 1, 0, 1, "1/3", 1, **OPTIONS)
