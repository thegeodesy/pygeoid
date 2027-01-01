from dataclasses import replace
from uuid import UUID

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.io._grid_axes import _grid_axes
from pygeoid.io._grid_seam import _grid_seam


def _source(west=0, east=360, *, wrap="none", seam="keep", order="descending"):
    return _grid_axes(
        west,
        east,
        -90,
        90,
        90,
        90,
        latitude_order=order,
        endpoint="require-aligned",
        seam=seam,
        wrap=wrap,
        max_nodes=100,
    )


def _raster(axes, *, equal=True):
    ny, nx = len(axes.latitude), len(axes.longitude)
    v = np.arange(ny * nx, dtype=float).reshape(ny, nx)
    mask = np.zeros((ny, nx), bool)
    mask[0, 0] = True
    r = v.copy() * -0.25
    if equal:
        v[:, -1] = v[:, 0]
        r[:, -1] = r[:, 0]
        mask[:, -1] = mask[:, 0]
    # Repeated meridian responses, not independent copies. A second unresolved
    # source remains distinct from the known standardised response.
    known = Source("common", True, UUID(int=1))
    unknown = Source("unresolved", False, UUID(int=2))
    q = Quantity.from_responses(
        v.ravel() * u.m, {known: r.ravel()[:, None], unknown: (2 * r).ravel()[:, None]}
    )
    ids = tuple(f"row{i}-col{j}" for i in range(ny) for j in range(nx))
    rows = ObservationVector(ids, q, tuple(mask.ravel()))
    # Second channel with another physical unit and a separate row mask.
    extra = mask.copy()
    extra[1, 2] = True
    columns = {
        "height": rows,
        "potential": ObservationVector(
            ids, Quantity.exact(v.ravel() * u.m**2 / u.s**2), tuple(extra.ravel())
        ),
    }
    return columns, mask


def _equal_rows(a, b):
    assert a.ids == b.ids and a.mask == b.mask
    assert a.values.original_unit == b.values.original_unit
    np.testing.assert_array_equal(
        a.values.nominal.magnitude, b.values.nominal.magnitude
    )
    assert tuple(a.values.responses) == tuple(b.values.responses)
    for key, value in a.values.responses.items():
        assert (value != b.values.responses[key]).nnz == 0


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_interior_repeated_seam_keep_and_reversible_collapse(order):
    axes = _source(order=order)
    columns, mask = _raster(axes)
    for collapse in (False, True):
        out = _grid_seam(
            axes, columns, display_bounds=(-180, 180), mask=mask, collapse=collapse
        )
        assert out.latitude == tuple(axes.latitude)
        assert out.repeated_seam and out.collapsed == collapse
        assert out.longitude == (
            (-180, -90, 0, 90) if collapse else (-180, -90, 0, 0, 90)
        )
        assert out.forward == ((2, 3, 0, 1) if collapse else (2, 3, 0, 4, 1))
        assert out.inverse == ((2, 3, 0, 1, 2) if collapse else (2, 4, 0, 1, 3))
        # Hand-derived source labels: no renumbering or collapsing pole rows.
        expected = tuple(f"row{i}-col{j}" for i in range(3) for j in out.forward)
        assert out.columns["height"].ids == expected
        np.testing.assert_array_equal(out.mask, mask[:, out.forward])
        old_axes, restored_mask, restored = out.restore()
        np.testing.assert_array_equal(old_axes.longitude, axes.longitude)
        np.testing.assert_array_equal(old_axes.latitude, axes.latitude)
        np.testing.assert_array_equal(restored_mask, mask)
        for channel in columns:
            _equal_rows(restored[channel], columns[channel])


def test_cut_aligned_and_fractional_origin():
    a = _source(-180, 180, wrap="minus180")
    columns, mask = _raster(a)
    out = _grid_seam(a, columns, display_bounds=(-180, 180), mask=mask)
    assert out.longitude == (-180, -90, 0, 90, 180)
    assert out.forward == out.inverse == (0, 1, 2, 3, 4)
    a = _source(-89.9, 270.1)
    columns, mask = _raster(a)
    out = _grid_seam(a, columns, display_bounds=(-180, 180), mask=mask, collapse=True)
    assert out.longitude == (-179.9, -89.9, 0.1, 90.1)
    assert out.forward == (3, 0, 1, 2)
    old_axes, _, restored = out.restore()
    np.testing.assert_array_equal(old_axes.longitude, a.longitude)
    _equal_rows(restored["height"], columns["height"])


def test_no_duplicate_and_invalid_grids():
    a = _source(seam="drop")
    columns, mask = _raster(a, equal=False)
    out = _grid_seam(a, columns, display_bounds=(-180, 180), mask=mask, collapse=True)
    assert not out.repeated_seam and not out.collapsed
    assert out.longitude == (-180, -90, 0, 90)
    _equal_rows(out.restore()[2]["height"], columns["height"])
    for bad in (
        replace(a, longitude=np.array([0, 90, 180, 271.0])),
        replace(a, longitude=np.ma.array(a.longitude, mask=False)),
        replace(a, latitude=a.latitude[::-1].copy() + 1),
    ):
        with pytest.raises(ValueError):
            _grid_seam(bad, columns, display_bounds=(-180, 180), mask=mask)
    with pytest.raises(ValueError):
        _grid_seam(a, columns, display_bounds=(-180, 179), mask=mask)
    with pytest.raises(ValueError):
        _grid_seam(a, columns, display_bounds=(-180, 180), mask=mask[:, :2])
    bad = dict(columns)
    bad["height"] = bad["height"].take(reversed(bad["height"].ids))
    with pytest.raises(ValueError, match="IDs"):
        _grid_seam(a, bad, display_bounds=(-180, 180), mask=mask)


@pytest.mark.parametrize("defect", ["nominal", "masked payload", "mask", "response"])
def test_inconsistent_duplicate_not_collapsed(defect):
    axes = _source()
    columns, mask = _raster(axes)
    vector = columns["height"]
    nominal = vector.values.nominal.magnitude.copy()
    responses = vector.values.responses
    flags = list(vector.mask)
    if defect == "nominal":
        nominal[9] += 1e-6
    elif defect == "masked payload":
        nominal[4] += 1e-6
    elif defect == "mask":
        flags[9] = not flags[9]
    else:
        key = next(iter(responses))
        r = responses[key].tolil()
        r[9, 0] += 1e-6
        responses[key] = r.tocsr()
    columns["height"] = ObservationVector(
        vector.ids, Quantity.from_responses(nominal * u.m, responses), flags
    )
    # Keep mode is lossless and permits the explicitly inconsistent samples.
    kept = _grid_seam(axes, columns, display_bounds=(-180, 180), mask=mask)
    _equal_rows(kept.restore()[2]["height"], columns["height"])
    with pytest.raises(ValueError, match="Inconsistent repeated seam"):
        _grid_seam(axes, columns, display_bounds=(-180, 180), mask=mask, collapse=True)


def test_partial_centres_and_wrapped_source():
    a = _grid_axes(
        170,
        -170,
        -10,
        10,
        10,
        10,
        latitude_order="descending",
        endpoint="require-aligned",
        seam="drop",
        wrap="minus180",
        max_nodes=4,
        registration="centre",
    )
    # This partial raster is regular in its original winding, not after the
    # display cut. The map explicitly retains the irregular display gap.
    v = ObservationVector(["a", "b", "c", "d"], Quantity.exact([1, 2, 3, 4] * u.cm))
    mask = np.zeros((2, 2), bool)
    out = _grid_seam(a, {"v": v}, display_bounds=(-180, 180), mask=mask)
    assert out.longitude == (-175, 175)
    assert out.latitude == (5, -5)
    assert out.columns["v"].ids == ("b", "a", "d", "c")
    restored, _, rows = out.restore()
    assert restored.requested == (170, -170, -10, 10)
    np.testing.assert_array_equal(restored.longitude, [175, -175])
    _equal_rows(rows["v"], v)
