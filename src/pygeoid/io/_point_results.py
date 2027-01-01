"""Rejoin labelled scalar results to their original point rows."""

import numpy as np
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.metrology import magnitude_in

from ._point_rows import _PointRow


def _point_results(rows, sites, values, *, unit):
    """Return ordered (original row, evaluation ID, nominal scalar or None) triples."""
    rows = tuple(rows)
    if (
        not isinstance(sites, FieldSites)
        or not isinstance(values, ObservationVector)
        or any(not isinstance(r, _PointRow) for r in rows)
    ):
        raise TypeError("Expected point rows, FieldSites and labelled values")
    ids = tuple(str(r.row) for r in rows)
    if (
        len(set(ids)) != len(ids)
        or set(ids) != set(sites.ids)
        or set(ids) != set(values.ids)
        or len(values.ids) != len(ids)
    ):
        raise ValueError("Incompatible result IDs")
    converted = magnitude_in(values.values.nominal, unit) * unit
    mask = np.asarray(values.mask if values.mask is not None else [False] * len(ids))
    if converted.shape != (len(ids),) or mask.shape != (len(ids),):
        raise ValueError("Invalid scalar result shape")
    index = {key: i for i, key in enumerate(values.ids)}
    return tuple(
        (row, key, None if mask[index[key]] else converted[index[key]])
        for row, key in zip(rows, ids, strict=True)
    )


def _point_table_field(
    model,
    lines,
    *,
    layout,
    ellipsoid,
    frame,
    epoch,
    missing_height,
    tide_system,
    mask,
    potential_unit,
    acceleration_unit,
):
    """Decode, locate, sample and rejoin nominal potential and acceleration."""
    from pygeoid.models._site_field import _site_field

    from ._point_rows import _decode_point_rows
    from ._point_sites import _point_sites

    rows = _decode_point_rows(lines, **layout)
    rows, sites = _point_sites(
        rows,
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
        missing_height=missing_height,
    )
    field, _ = _site_field(model, sites, tide_system=tide_system, mask=mask)
    channels = (
        field.field.samples.rows,
        *field.field.gradient.components,
        field.inward,
        field.magnitude,
    )
    units = (potential_unit, *([acceleration_unit] * (len(channels) - 1)))
    joined = [
        _point_results(rows, sites, c, unit=u)
        for c, u in zip(channels, units, strict=True)
    ]
    return rows, sites, tuple(joined)
