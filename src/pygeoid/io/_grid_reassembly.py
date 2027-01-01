"""Reassemble independently labelled grid table fragments."""

from numbers import Integral

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import scientific_record
from thegeodesy.metrology import Quantity, magnitude_in

from ._grid_snapshot import _grid_dimensions


def _scalar(value, unit):
    """Require a single finite real magnitude in the declared unit."""
    raw = magnitude_in(value, unit)
    if (
        np.ndim(raw) != 0
        or np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or not np.isfinite(float(raw))
    ):
        raise ValueError("Invalid scalar result or coordinate")
    return float(raw)


def _reassemble_grid(fragments, *, expected_metadata):
    """Return ordered observation columns from explicitly indexed fragments.

    Each fragment is (metadata, rows), with rows as emitted by _grid_results.
    Metadata is the independently declared whole-grid snapshot metadata.
    Original flat row-major IDs, coordinates, height and mask must agree.
    Missing values are allowed only at explicitly masked grid nodes. Input
    fragments may arrive in any order; no coordinates are sorted or repaired.
    Memory is bounded by the output arrays and one input fragment.
    """
    ids, mask, quantities = _grid_dimensions(expected_metadata)
    ny, nx = expected_metadata["shape"]
    lat, lon = (
        expected_metadata[k].nominal.m_as(u.deg) for k in ("latitude", "longitude")
    )
    height = expected_metadata["height"].values.nominal.m_as(u.m)
    digest = scientific_record(expected_metadata)["sha256"]
    west, east, *_ = expected_metadata["sampled_unwrapped"]
    seen = np.zeros(len(ids), dtype=bool)
    arrays = [np.zeros(len(ids)) for _ in quantities]
    units = [u.Unit(unit) for _, unit in quantities]
    for metadata, rows in fragments:
        if scientific_record(metadata)["sha256"] != digest:
            raise ValueError("Incompatible fragment metadata")
        for node, values in rows:
            index = node["ids"]
            if (
                isinstance(index, (bool, np.bool_))
                or not isinstance(index, Integral)
                or not 0 <= index < ny * nx
            ):
                raise ValueError("Invalid original grid index")
            if seen[index]:
                raise ValueError("Duplicate original grid index")
            i, j = divmod(index, nx)
            h = height if np.ndim(height) == 0 else height[index]
            expected = west + (east - west) * j / max(nx - 1, 1)
            unwrapped = lon[j] + 360 * np.rint((expected - lon[j]) / 360)
            if j == 0:
                unwrapped = west
            if j == nx - 1:
                unwrapped = east
            physical = i * nx + (0 if east - west == 360 and j == nx - 1 else j)
            if (
                _scalar(node["latitude"], u.deg) != lat[i]
                or _scalar(node["longitude"], u.deg) != lon[j]
                or _scalar(node["height"], u.m) != h
                or _scalar(node["unwrapped"], u.deg) != unwrapped
                or isinstance(node["physical_id"], (bool, np.bool_))
                or not isinstance(node["physical_id"], Integral)
                or node["physical_id"] != physical
                or type(node["missing"]) not in (bool, np.bool_)
                or node["missing"] != mask[index]
                or len(values) != len(units)
            ):
                raise ValueError("Grid orientation, height, mask or quantities differ")
            for array, value, unit in zip(arrays, values, units, strict=True):
                if mask[index]:
                    if value is not None:
                        raise ValueError("Masked node supplied a result")
                else:
                    if value is None:
                        raise ValueError("Undeclared masked hole")
                    if value.units != unit:
                        raise ValueError("Incompatible grid result unit")
                    array[index] = _scalar(value, unit)
            seen[index] = True
    if not seen.all():
        raise ValueError("Missing original grid index")
    return {
        name: ObservationVector(ids, Quantity.exact(a * unit), mask)
        for a, (name, _), unit in zip(arrays, quantities, units, strict=True)
    }
