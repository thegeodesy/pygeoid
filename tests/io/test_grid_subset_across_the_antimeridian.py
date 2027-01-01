import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._grid_crop import _grid_crop


def _settings(**kw):
    return (
        dict(
            registration="node",
            latitude_order="ascending",
            longitude_order="ascending",
            endpoint="require-aligned",
            seam="keep",
            wrap="minus180",
            crop_wrap="cross-antimeridian",
            max_nodes=1000,
        )
        | kw
    )


@pytest.mark.parametrize("latitude_order", ["ascending", "descending"])
@pytest.mark.parametrize("longitude_order", ["ascending", "descending"])
def test_wrapped_global_duplicate_seam(latitude_order, longitude_order):
    # Independent source IDs encode (row, column) in each value. The two
    # seam columns have distinct stored data; never average or delete them.
    values = 100 * np.arange(5)[:, None] + np.arange(9)[None, :]
    missing = values % 3 == 0
    r = _grid_crop(
        values * u.mGal,
        (-180, 180, -2, 2),
        (45, 1),
        (135, -90, -1, 0),
        mask=missing,
        **_settings(latitude_order=latitude_order, longitude_order=longitude_order),
    )
    desc_y = latitude_order == "descending"
    desc_x = longitude_order == "descending"
    rows = [2, 3] if desc_y else [1, 2]
    cols = [0, 1, 6, 7, 8] if desc_x else [0, 1, 2, 7, 8]
    x = [180, 135, -90, -135, -180] if desc_x else [-180, -135, -90, 135, 180]
    lon = [-180 if a == 180 else a for a in x]
    np.testing.assert_array_equal(r.row_indices, rows)
    np.testing.assert_array_equal(r.column_indices, cols)
    np.testing.assert_array_equal(r.unwrapped_longitude, x)
    np.testing.assert_array_equal(r.longitude, lon)
    np.testing.assert_array_equal(r.latitude, [0, -1] if desc_y else [-1, 0])
    assert r.requested == (135, -90, -1, 0)
    assert r.source_requested == (-180, 180, -2, 2)
    assert r.registration == "node"
    assert r.source_spacing == (45, 1)
    assert r.latitude_order == latitude_order and r.longitude_order == longitude_order
    assert (r.endpoint, r.seam, r.wrap, r.crop_wrap) == (
        "require-aligned",
        "keep",
        "minus180",
        "cross-antimeridian",
    )
    assert r.latitude_edges is r.longitude_edges is None
    assert r.source_duplicate_seam and r.seam_columns == (0, 8)
    assert r.values.units == u.mGal
    expected = [[100 * i + j for j in cols] for i in rows]
    np.testing.assert_array_equal(r.values.magnitude, expected)
    np.testing.assert_array_equal(r.mask, np.asarray(expected) % 3 == 0)
    assert not r.values.magnitude.flags.writeable


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_centre_edges_and_unaligned_crop(order):
    values = np.arange(16, dtype=np.int16).reshape(4, 4)
    r = _grid_crop(
        values,
        (170, -170, -6, 6),
        (5, 3),
        (175, -175, -3, 3),
        **_settings(
            registration="centre",
            latitude_order=order,
            longitude_order=order,
            seam="drop",
        ),
    )
    assert r.source_shape == (4, 4)
    assert not r.source_duplicate_seam and r.seam_columns == ()
    np.testing.assert_array_equal(r.row_indices, [1, 2])
    np.testing.assert_array_equal(r.column_indices, [1, 2])
    rev = slice(None, None, -1) if order == "descending" else slice(None)
    np.testing.assert_array_equal(r.latitude, np.array([-1.5, 1.5])[rev])
    np.testing.assert_array_equal(r.longitude, np.array([177.5, -177.5])[rev])
    np.testing.assert_array_equal(r.unwrapped_longitude, np.array([177.5, 182.5])[rev])
    np.testing.assert_array_equal(r.latitude_edges, np.array([[-3, 0], [0, 3]])[rev])
    np.testing.assert_array_equal(
        r.longitude_edges, np.array([[175, 180], [180, 185]])[rev]
    )
    np.testing.assert_array_equal(r.values, [[5, 6], [9, 10]])
    assert r.values.dtype == np.int16 and r.mask is None
    # Both centres would lie inside the smaller rectangle, but their
    # whole cells do not. Reject rather than silently interpolate.
    with pytest.raises(ValueError, match="no complete"):
        _grid_crop(
            values,
            (170, -170, -6, 6),
            (5, 3),
            (176, -176, -2, 2),
            **_settings(registration="centre", seam="drop"),
        )
    n = _grid_crop(
        np.arange(25).reshape(5, 5),
        (170, -170, -6, 6),
        (5, 3),
        (176, -176, -2, 2),
        **_settings(seam="drop"),
    )
    np.testing.assert_array_equal(n.row_indices, [2])
    np.testing.assert_array_equal(n.column_indices, [2])
    np.testing.assert_array_equal(n.values, [[12]])
    assert n.longitude_edges is None


def test_both_longitude_conventions_full_circle_and_closed_bounds():
    # A negative requested longitude selects the corresponding eastern
    # longitude on a 0..360 degree stored raster without rewriting labels.
    values = np.arange(5)[None, :]
    args = (values, (0, 360, 0, 0), (90, 1))
    kw = _settings(wrap="none", crop_wrap="none")
    wrapped = _grid_crop(*args, (-90, -90, 0, 0), **kw)
    np.testing.assert_array_equal(wrapped.column_indices, [3])
    np.testing.assert_array_equal(wrapped.longitude, [270])
    # Zero-width physical seam selects both copies, not the whole circle.
    zero = _grid_crop(*args, (0, 0, 0, 0), **kw)
    np.testing.assert_array_equal(zero.column_indices, [0, 4])
    np.testing.assert_array_equal(zero.values, [[0, 4]])
    assert zero.seam_columns == (0, 4)
    full = _grid_crop(*args, (-180, 180, 0, 0), **kw)
    np.testing.assert_array_equal(full.column_indices, np.arange(5))
    drop = _grid_crop(
        values[:, :-1], (0, 360, 0, 0), (90, 1), (0, 0, 0, 0), **(kw | {"seam": "drop"})
    )
    np.testing.assert_array_equal(drop.column_indices, [0])
    assert not drop.source_duplicate_seam and drop.seam_columns == ()


def test_decimal_membership_not_rounded():
    # Eastern labels at 179.8, 179.9, 180.0, 180.1, 180.2, 180.3
    # are generated from exact decimal index products. Distinct requested
    # edges can round to the same float, but must not change membership.
    values = np.arange(6)[None, :]
    args = (values, ("179.8", "-179.7", 0, 0), ("0.1", 1))
    kw = _settings(seam="drop")
    exact = _grid_crop(*args, ("180", "180.1", 0, 0), **kw)
    outer = _grid_crop(*args, ("180.000000000000001", "180.1", 0, 0), **kw)
    np.testing.assert_array_equal(exact.column_indices, [2, 3])
    np.testing.assert_array_equal(outer.column_indices, [3])
    assert float("180.000000000000001") == 180.0


def test_native_missing_and_invalid_metadata():
    values = np.array([[0.0, np.nan], [-999.0, 42.0]])
    flags = np.array([[False, True], [True, False]])
    args = (values, (170, 180, -1, 1), (10, 2), (170, 180, -1, 1))
    r = _grid_crop(*args, mask=flags, **_settings(seam="drop"))
    np.testing.assert_array_equal(r.mask, flags)
    np.testing.assert_array_equal(r.values, values)
    assert np.isnan(r.values[0, 1]) and r.values[1, 0] == -999
    values[:] = 11
    flags[:] = False
    assert r.values[0, 0] == 0 and r.mask[0, 1]
    for kw in (
        {"registration": "unknown"},
        {"longitude_order": "unknown"},
        {"max_nodes": 2},
        {"crop_wrap": "maybe"},
        {"mask": [[1, 0], [0, 0]]},
        {"mask": [[True]]},
        {"mask": np.ma.array(flags, mask=False)},
    ):
        with pytest.raises(ValueError):
            _grid_crop(*args, **(_settings(seam="drop") | kw))
    with pytest.raises(ValueError):
        _grid_crop(np.ma.array(values, mask=flags), *args[1:], **_settings(seam="drop"))
    with pytest.raises(ValueError):
        _grid_crop(values[:, :-1], *args[1:], **_settings(seam="drop"))
    for bounds in ((170, 180, 2, 3), (170, 180, -91, 1), (float("nan"), 180, -1, 1)):
        with pytest.raises(ValueError):
            _grid_crop(*args[:3], bounds, **_settings(seam="drop"))
    with pytest.raises(ValueError):
        _grid_crop(
            *args[:3], (175, -175, -1, 1), **_settings(seam="drop", crop_wrap="none")
        )


def test_cell_edges_and_embedded_masks_cannot_collapse():
    with pytest.raises(ValueError, match="precision"):
        _grid_crop(
            [[1]],
            ("170", "170.000000000000001", 0, 1),
            ("1e-15", 1),
            ("170", "170.000000000000001", 0, 1),
            **_settings(registration="centre", seam="drop"),
        )
    args = ((170, 180, 0, 0), (10, 1), (170, 180, 0, 0))
    with pytest.raises(ValueError):
        _grid_crop([[np.ma.masked, 1]], *args, **_settings(seam="drop"))
    with pytest.raises(ValueError):
        _grid_crop(
            [[0, 1]],
            *args,
            mask=[[np.ma.array(False, mask=True), True]],
            **_settings(seam="drop"),
        )
