"""Portable snapshots of small, ordered static evaluation grids."""

from dataclasses import asdict
from hashlib import sha256

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import load_record, save_record, scientific_record
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height

from pygeoid.models import GravityModel

from ._grid_axes import _GridAxes


def _grid_metadata(
    axes, *, height, mask, model, ellipsoid, frame, epoch, datum_evidence, quantities
):
    """Declare a grid independently of its values for subsequent replay checks.

    Axes are sampled in latitude-major order. Height is a scalar or flattened
    row-major ellipsoidal Height (effective evaluation height, not a request
    or proxy). Quantities is an ordered mapping of result names to units.
    The caller declares datum evidence and the common body-fixed frame.
    """
    if (
        not isinstance(axes, _GridAxes)
        or not isinstance(model, GravityModel)
        or not isinstance(ellipsoid, Ellipsoid)
        or not isinstance(epoch, Epoch)
        or epoch.shape
        or frame is None
        or model.frame != frame
        or model.body != ellipsoid.body
        or not isinstance(height, Height)
        or height.reference.kind != "ellipsoidal"
        or not isinstance(datum_evidence, str)
        or not datum_evidence.strip()
    ):
        raise ValueError("Require explicit aligned grid and datum metadata")
    for axis in (axes.latitude, axes.longitude):
        if (
            hasattr(axis, "units")
            or np.ma.is_masked(axis)
            or np.asarray(axis).dtype.kind not in "fiu"
            or np.ndim(axis) != 1
        ):
            raise ValueError("Expected unmasked grid axes in degrees")
    shape = (len(axes.latitude), len(axes.longitude))
    if np.ma.is_masked(mask) or np.asarray(mask).dtype != bool:
        raise ValueError("Require original boolean grid mask")
    if np.shape(mask) != shape or height.values.nominal.shape not in (
        (),
        (shape[0] * shape[1],),
    ):
        raise ValueError("Invalid mask or effective height dimensions")
    # Identify the actual retained coefficient series, including synthetic
    # models and modified models with the same original source descriptor.
    digest = sha256()
    for series in (model.coefficients.cosine, model.coefficients.sine):
        digest.update(np.asarray(series, dtype="<f8").tobytes())
    metadata = dict(
        dimensions=("latitude", "longitude"),
        shape=shape,
        latitude=Quantity.exact(np.asarray(axes.latitude) * u.deg),
        longitude=Quantity.exact(np.asarray(axes.longitude) * u.deg),
        requested=tuple(map(str, axes.requested)),
        sampled_unwrapped=tuple(map(float, axes.sampled_unwrapped)),
        height=height,
        mask=np.asarray(mask).tolist(),
        model=dict(
            name=model.name,
            body=model.body,
            tide_system=model.tide_system,
            first_degree=int(model.first_degree),
            degree=model.degree,
            gm=Quantity.exact(model.gm),
            radius=Quantity.exact(model.radius),
            source=None if model.source is None else asdict(model.source),
            coefficient_sha256=digest.hexdigest(),
        ),
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
        datum_evidence=datum_evidence,
        quantities=tuple((name, str(unit)) for name, unit in quantities.items()),
    )
    _grid_dimensions(metadata)
    return metadata


def _grid_dimensions(metadata):
    if not isinstance(metadata, dict) or set(metadata) != {
        "dimensions",
        "shape",
        "latitude",
        "longitude",
        "requested",
        "sampled_unwrapped",
        "height",
        "mask",
        "model",
        "ellipsoid",
        "frame",
        "epoch",
        "datum_evidence",
        "quantities",
    }:
        raise ValueError("Missing or unexpected grid metadata or dimensions")
    try:
        ny, nx = metadata["shape"]
        lat, lon = (metadata[k].nominal.m_as(u.deg) for k in ("latitude", "longitude"))
        height = metadata["height"]
        mask = np.asarray(metadata["mask"])
        quantities = metadata["quantities"]
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError("Missing or invalid grid dimensions") from exc
    if (
        metadata.get("dimensions") != ("latitude", "longitude")
        or type(ny) is not int
        or type(nx) is not int
        or min(ny, nx) <= 0
        or lat.shape != (ny,)
        or lon.shape != (nx,)
        or not np.isfinite(lat).all()
        or not np.isfinite(lon).all()
        or np.any(abs(lat) > 90)
        or not isinstance(height, Height)
        or height.reference.kind != "ellipsoidal"
        or height.values.nominal.shape not in ((), (ny * nx,))
        or mask.shape != (ny, nx)
        or mask.dtype != bool
        or not quantities
        or any(
            not isinstance(name, str) or not name.strip() or not isinstance(unit, str)
            for name, unit in quantities
        )
        or len(set(name for name, _ in quantities)) != len(quantities)
    ):
        raise ValueError("Missing or swapped grid dimensions")
    return tuple(map(str, range(ny * nx))), mask.ravel(), quantities


def _check_columns(metadata, columns):
    ids, mask, quantities = _grid_dimensions(metadata)
    if not isinstance(columns, dict) or set(columns) != {
        name for name, _ in quantities
    }:
        raise ValueError("Missing or unexpected grid result columns")
    for name, unit in quantities:
        vector = columns[name]
        if (
            not isinstance(vector, ObservationVector)
            or vector.ids != ids
            or str(vector.values.original_unit) != unit
            or np.any(mask & ~np.asarray(vector.mask))
        ):
            raise ValueError("Grid column IDs, units or original mask differ")


def _save_grid_snapshot(path, metadata, columns):
    """Write the existing data-only scientific JSON format, without overwrite."""
    _check_columns(metadata, columns)
    save_record(path, dict(schema="static-grid/1", metadata=metadata, columns=columns))


def _load_grid_snapshot(path, *, expected_metadata):
    """Check against independently declared metadata and reopen ordered columns.

    The record checksum detects accidental corruption. The independently
    supplied metadata detects stale axes, source, body, datum, heights and
    quantity settings even when a stale record has a valid checksum.
    """
    data = load_record(path)
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "metadata", "columns"}
        or data["schema"] != "static-grid/1"
    ):
        raise ValueError("Unsupported grid snapshot")
    metadata = data["metadata"]
    _check_columns(metadata, data["columns"])
    if (
        scientific_record(metadata)["sha256"]
        != scientific_record(expected_metadata)["sha256"]
    ):
        raise ValueError("Stale grid metadata")
    return metadata, {name: data["columns"][name] for name, _ in metadata["quantities"]}
