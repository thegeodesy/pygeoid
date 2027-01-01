from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data.records import load_record, save_record
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.io._grid_axes import _grid_axes
from pygeoid.io._grid_snapshot import (
    _grid_metadata,
    _load_grid_snapshot,
    _save_grid_snapshot,
)
from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._rectangular_field import _rectangular_field


def _example():
    model = GravityModel(
        name="monopole",
        body="X",
        frame="F",
        tide_system="zero-tide",
        gm=1e13 * u.m**3 / u.s**2,
        radius=1000 * u.km,
        coefficients=Harmonics([1], [0]),
        source=ModelSource("synthetic", "0" * 64),
    )
    ellipsoid = Ellipsoid("sphere", "X", 1000 * u.km, 0)
    epoch = Epoch(2451545, scale="tt")
    axes = _grid_axes(
        0,
        120,
        -30,
        30,
        60,
        60,
        latitude_order="descending",
        endpoint="inclusive",
        seam="keep",
        wrap="none",
        max_nodes=6,
    )
    height = np.array([[0, 200, 400], [600, 800, 1000]]) * u.km
    mask = np.array([[False, True, False], [False, False, False]])
    kwargs = dict(
        height=Height(height.ravel(), VerticalReference("ellipsoidal", "sphere", None)),
        mask=mask,
        model=model,
        ellipsoid=ellipsoid,
        frame="F",
        epoch=epoch,
        datum_evidence="synthetic sphere height",
        quantities={"potential": u.m**2 / u.s**2, "inward": u.m / u.s**2},
    )
    _, result, _ = next(
        _rectangular_field(
            model,
            axes.latitude * u.deg,
            axes.longitude * u.deg,
            height,
            ellipsoid=ellipsoid,
            frame="F",
            epoch=epoch,
            tide_system="zero-tide",
            mask=mask,
            block_size=6,
        )
    )
    columns = {"potential": result.field.samples.rows, "inward": result.inward}
    return axes, kwargs, columns


def test_reopen_actual_grid(tmp_path):
    axes, kwargs, columns = _example()
    path = tmp_path / "grid.json"
    _save_grid_snapshot(path, _grid_metadata(axes, **kwargs), columns)
    metadata, values = _load_grid_snapshot(
        path, expected_metadata=_grid_metadata(axes, **kwargs)
    )
    assert metadata["dimensions"] == ("latitude", "longitude")
    assert metadata["shape"] == (2, 3)
    assert (
        metadata["frame"] == "F"
        and metadata["datum_evidence"] == kwargs["datum_evidence"]
    )
    assert metadata["model"]["source"]["sha256"] == "0" * 64
    assert metadata["ellipsoid"] == kwargs["ellipsoid"]
    assert metadata["epoch"] == kwargs["epoch"]
    assert metadata["height"].reference == kwargs["height"].reference
    np.testing.assert_array_equal(metadata["latitude"].nominal.m_as(u.deg), [30, -30])
    np.testing.assert_array_equal(
        metadata["longitude"].nominal.m_as(u.deg), [0, 60, 120]
    )
    np.testing.assert_array_equal(metadata["mask"], kwargs["mask"])
    np.testing.assert_array_equal(
        metadata["height"].values.nominal.m_as(u.km), [0, 200, 400, 600, 800, 1000]
    )
    assert tuple(values) == ("potential", "inward")
    for key, col in values.items():
        assert col.ids == tuple(map(str, range(6)))
        assert col.mask == columns[key].mask
        assert col.values.original_unit == columns[key].values.original_unit
        np.testing.assert_array_equal(
            col.values.nominal.magnitude, columns[key].values.nominal.magnitude
        )
    # Independent point-mass field at r=a+h, including the retained masked value.
    r = np.arange(1e6, 2.01e6, 2e5)
    np.testing.assert_allclose(
        values["potential"].values.nominal.m_as(u.m**2 / u.s**2),
        1e13 / r,
        atol=1e-8,
        rtol=0,
    )
    np.testing.assert_allclose(
        values["inward"].values.nominal.m_as(u.m / u.s**2),
        1e13 / r**2,
        atol=1e-14,
        rtol=0,
    )
    with pytest.raises(FileExistsError):
        _save_grid_snapshot(path, metadata, columns)


def test_reject_stale_and_malformed(tmp_path):
    axes, kwargs, columns = _example()
    metadata = _grid_metadata(axes, **kwargs)
    path = tmp_path / "grid.json"
    _save_grid_snapshot(path, metadata, columns)
    updated = dict(
        kwargs, model=replace(kwargs["model"], coefficients=Harmonics([2], [0]))
    )
    with pytest.raises(ValueError, match="Stale"):
        _load_grid_snapshot(path, expected_metadata=_grid_metadata(axes, **updated))
    updated = dict(kwargs, height=Height(10 * u.m, kwargs["height"].reference))
    with pytest.raises(ValueError, match="Stale"):
        _load_grid_snapshot(path, expected_metadata=_grid_metadata(axes, **updated))
    for dims in (None, ("longitude", "latitude")):
        # A valid new scientific checksum cannot rescue structurally wrong axes.
        record = load_record(path)
        if dims is None:
            del record["metadata"]["dimensions"]
        else:
            record["metadata"]["dimensions"] = dims
        bad = tmp_path / f"{dims is None}.json"
        save_record(bad, record)
        with pytest.raises(ValueError, match="dimensions"):
            _load_grid_snapshot(bad, expected_metadata=metadata)
    bad = dict(
        columns,
        potential=columns["potential"].take(tuple(reversed(columns["potential"].ids))),
    )
    with pytest.raises(ValueError, match="IDs"):
        _save_grid_snapshot(tmp_path / "bad.json", metadata, bad)
    bad = dict(columns, potential=replace(columns["potential"], mask=(False,) * 6))
    with pytest.raises(ValueError, match="mask"):
        _save_grid_snapshot(tmp_path / "bad.json", metadata, bad)


def test_invalid_axes_or_epoch():
    axes, kwargs, _ = _example()
    with pytest.raises(ValueError, match="axes"):
        _grid_metadata(
            replace(axes, latitude=np.ma.array(axes.latitude, mask=[False, True])),
            **kwargs,
        )
    with pytest.raises(ValueError, match="axes"):
        _grid_metadata(replace(axes, longitude=axes.longitude * u.rad), **kwargs)
    with pytest.raises(ValueError, match="metadata"):
        _grid_metadata(
            axes, **(kwargs | {"epoch": Epoch([2451545, 2451546], scale="tt")})
        )
