from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.io._grid_axes import _GridAxes
from pygeoid.io._grid_extent import _grid_extent
from pygeoid.io._grid_results import _grid_results
from pygeoid.io._grid_snapshot import (
    _grid_metadata,
    _load_grid_snapshot,
    _save_grid_snapshot,
)
from pygeoid.models import GlobalGravityModel, ModelSource

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2


def test_public_grid_registered_snapshot_and_replay(tmp_path):
    model = GlobalGravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
        source=ModelSource("synthetic", "0" * 64),
    )
    surface = Ellipsoid("sphere", "Earth", 3 * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    h = np.array([[0, 0.25, 0], [1, 1.5, 1]]) * u.m
    missing = np.array([[False, True, False], [False, False, True]])
    bounds = (0, 360, -30, 30)
    registration = dict(
        registration="node",
        latitude_order="descending",
        endpoint="require-aligned",
        seam="keep",
        wrap="none",
        max_nodes=6,
        height=h,
        block_size=2,
        mask=missing,
    )
    requested, axes, _ = _grid_extent(*bounds, 180, 60, **registration)
    assert requested == bounds
    assert axes.sampled_unwrapped == (0, 360, -30, 30)
    evaluated = model.evaluate_grid(
        axes.latitude * u.deg,
        axes.longitude * u.deg,
        h,
        ellipsoid=surface,
        frame="F",
        epoch=epoch,
        tide_system="zero-tide",
        mask=missing,
        block_size=2,
    )
    ids = tuple(evaluated.ids.ravel())
    assert ids == tuple(map(str, range(6)))
    assert evaluated.axes == ("latitude", "longitude")
    np.testing.assert_array_equal(evaluated.mask, missing)
    np.testing.assert_array_equal(evaluated.height.m_as(u.m), h.m_as(u.m))
    np.testing.assert_array_equal(evaluated.latitude.m_as(u.deg), [30, -30])
    np.testing.assert_array_equal(evaluated.longitude.m_as(u.deg), [0, 180, 360])
    quantities = {"potential": POT, "down": ACC, "spin_down": ACC}
    cols = {
        name: ObservationVector(ids, result.values, tuple(missing.ravel()))
        for name, result in zip(
            quantities,
            (
                evaluated.gravitational_potential,
                evaluated.gravitational_acceleration[2],
                evaluated.centrifugal_acceleration[2],
            ),
            strict=True,
        )
    }
    # The metadata is declared independently of the field values.
    metadata = _grid_metadata(
        axes,
        height=Height(
            h.ravel(), VerticalReference("ellipsoidal", "sphere", "zero-tide")
        ),
        mask=missing,
        model=model,
        ellipsoid=surface,
        frame="F",
        epoch=epoch,
        datum_evidence="synthetic ellipsoidal heights",
        quantities=quantities,
    )
    path = tmp_path / "grid.json"
    _save_grid_snapshot(path, metadata, cols)
    stored, replay = _load_grid_snapshot(path, expected_metadata=metadata)
    assert stored["dimensions"] == evaluated.axes and stored["shape"] == (2, 3)
    assert stored["epoch"] == epoch and stored["ellipsoid"] == surface
    assert stored["model"]["source"]["sha256"] == model.source.sha256
    np.testing.assert_array_equal(stored["latitude"].nominal.m_as(u.deg), [30, -30])
    np.testing.assert_array_equal(
        stored["longitude"].nominal.m_as(u.deg), [0, 180, 360]
    )
    np.testing.assert_array_equal(
        stored["height"].values.nominal.m_as(u.m), h.magnitude.ravel()
    )
    np.testing.assert_array_equal(stored["mask"], missing)
    for key in quantities:
        assert replay[key].ids == ids and replay[key].mask == tuple(missing.ravel())
        assert replay[key].values.original_unit == quantities[key]
        # The snapshot is exact for these values, including missing
        # rows' retained nominal placeholders.
        np.testing.assert_array_equal(
            replay[key].values.nominal.magnitude, cols[key].values.nominal.magnitude
        )

    # Independently reconstruct registration from stored axes and original
    # explicit settings; never reshape/reorder values to make them match.
    stored_axes = _GridAxes(
        tuple(map(float, stored["requested"])),
        stored["longitude"].nominal.m_as(u.deg),
        stored["latitude"].nominal.m_as(u.deg),
        stored["sampled_unwrapped"],
    )
    _, _, blocks = _grid_extent(
        *bounds,
        180,
        60,
        stored_axes=stored_axes,
        **(
            registration
            | {
                "height": stored["height"].values.nominal.reshape(2, 3),
                "mask": np.asarray(stored["mask"]),
                "block_size": 4,
            }
        ),
    )
    blocks = tuple(blocks)
    # Supply each restored column in reverse label order within its block.
    groups = tuple(
        {
            key: col.take(tuple(map(str, block["ids"][::-1])))
            for key, col in replay.items()
        }
        for block in blocks
    )
    rows = list(_grid_results(blocks, groups, quantities=quantities))
    assert [node["ids"] for node, _ in rows] == list(range(6))
    assert [node["physical_id"] for node, _ in rows] == [0, 1, 0, 3, 4, 3]
    assert [node["unwrapped"].m_as(u.deg) for node, _ in rows] == [0, 180, 360] * 2
    assert [node["latitude"].m_as(u.deg) for node, _ in rows] == [30] * 3 + [-30] * 3
    assert [
        node["height"].m_as(u.m) for node, _ in rows
    ] == h.magnitude.ravel().tolist()

    # Independent spherical monopole, r=a+h; no spin is a legitimate
    # exactly zero component, not absent data. Positive downward gravity.
    for i, (_, values) in enumerate(rows):
        if missing.ravel()[i]:
            assert values == (None, None, None)
        else:
            r = 3 + h.magnitude.ravel()[i]
            assert values[0].m_as(POT) == pytest.approx(4 / r, abs=2e-14, rel=0)
            assert values[1].m_as(ACC) == pytest.approx(4 / r**2, abs=2e-14, rel=0)
            assert values[2].m_as(ACC) == 0
    assert rows[0][1] == rows[2][1]  # duplicate seam, same physical support
    assert rows[3][1][2].magnitude == 0 and rows[5][1][2] is None
    converted = list(
        _grid_results(blocks, groups, quantities=quantities | {"down": u.cm / u.s**2})
    )
    assert converted[0][1][1].units == u.cm / u.s**2
    assert converted[0][1][1].magnitude == pytest.approx(400 / 9, abs=2e-12, rel=0)
    assert converted[1][1][1] is None
    with pytest.raises(ValueError):
        list(_grid_results(blocks, groups, quantities=quantities | {"down": u.s}))

    # Independent geometry reconstruction must reject changed registration
    # and row order even though dimensions match.
    for other in (
        registration | {"latitude_order": "ascending"},
        registration | {"seam": "drop"},
    ):
        with pytest.raises(ValueError):
            _grid_extent(*bounds, 180, 60, stored_axes=stored_axes, **other)

    # Same number of samples but wrong units cannot be saved as gravity.
    bad = dict(
        cols, down=replace(cols["down"], values=Quantity.exact(np.zeros(6) * u.s))
    )
    invalid = tmp_path / "invalid.json"
    with pytest.raises(ValueError, match="units"):
        _save_grid_snapshot(invalid, metadata, bad)
    assert not invalid.exists()
    with pytest.raises(ValueError, match="Stale"):
        _load_grid_snapshot(
            path,
            expected_metadata=metadata
            | {
                "quantities": (
                    ("potential", str(POT)),
                    ("down", str(u.cm / u.s**2)),
                    ("spin_down", str(ACC)),
                )
            },
        )
