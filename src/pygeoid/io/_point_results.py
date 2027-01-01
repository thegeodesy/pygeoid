"""Rejoin labelled scalar results to their original point rows."""

from collections.abc import Mapping

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.metrology import magnitude_in

from ._field_exchange import _field_exchange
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


def _stream_point_results(
    stream, rows, sites, channels, *, units, coordinates, missing, mask_reasons
):
    """Write supplied scalar channels, including signed local components.

    Parameters
    ----------
    stream : writable text stream
        Destination for the existing field exchange CSV.
    rows : iterable of _PointRow
        Original decoded rows, in source order.
    sites : FieldSites
        Labelled point supports. Source row numbers are evaluation IDs.
    channels : mapping of str to ObservationVector
        Supplied scalar quantities (including any signed N/E/D components).
        Each channel must contain exactly the source row IDs independently.
    units : mapping of str to pint.Unit
        Output units, in requested channel order.
    coordinates : mapping of str to pint.Unit
        Requested input coordinate columns; latitude and longitude are
        decoded degrees and height is the original height in metres.
    missing : str
        Missing marker passed to the field exchange writer.
    mask_reasons : mapping of str to mapping of str to str
        Supplied nonempty reasons indexed by channel and masked evaluation
        ID; missing and surplus reasons are rejected.

    Returns
    -------
    count : int
        Number of rows written.
    metadata : tuple
        (original row, evaluation ID, channel-to-reason mapping) per row,
        preserving source identifiers even when station names repeat.
        The numeric exchange format cannot embed free-text mask reasons.

    Notes
    -----
    Validate all channel IDs, dimensions and nominal scalars before emitting
    any rows. No field evaluation, magnitude or sign conversion is inferred.
    """
    rows = tuple(rows)
    ids = tuple(str(r.row) for r in rows if isinstance(r, _PointRow))
    if (
        not ids
        or len(ids) != len(rows)
        or len(set(ids)) != len(ids)
        or not isinstance(sites, FieldSites)
        or set(ids) != set(sites.ids)
        or not all(
            isinstance(m, Mapping) for m in (channels, units, coordinates, mask_reasons)
        )
        or not units
        or set(channels) != set(units)
        or set(mask_reasons) - set(units)
        or set(coordinates) - {"latitude", "longitude", "height"}
    ):
        raise ValueError("Invalid point exchange declaration or IDs")

    joined = {}
    reasons = {}
    for name, unit in units.items():
        entries = _point_results(rows, sites, channels[name], unit=unit)
        reason = mask_reasons.get(name, {})
        if (
            not isinstance(reason, Mapping)
            or set(reason) != {key for _, key, v in entries if v is None}
            or any(not isinstance(x, str) or not x.strip() for x in reason.values())
        ):
            raise ValueError("Expected explicit reasons for masked IDs only")
        for _, _, value in entries:
            if value is not None:
                x = value.m_as(unit)
                if np.ma.is_masked(x) or not np.isfinite(x):
                    raise ValueError("Invalid scalar result")
        joined[name] = entries
        reasons[name] = dict(reason)

    def node(row, key):
        values = {
            "latitude": row.latitude * u.deg,
            "longitude": row.longitude * u.deg,
            "height": None if row.height is None else row.height * u.m,
        }
        for name, unit in coordinates.items():
            value = values[name]
            # Even an entirely absent height column has length dimension.
            if value is None:
                magnitude_in(1 * u.m, unit)
            else:
                x = magnitude_in(value, unit)
                if not np.isfinite(x):
                    raise ValueError("Invalid scalar coordinate")
        return values | {"ids": key, "missing": False}

    # Preflight coordinate dimensions too; preserve original rather than
    # synthesised height, and stream one row per block.
    for row, key in zip(rows, ids, strict=True):
        node(row, key)
    blocks = (
        ((node(row, key), tuple(joined[name][i][2] for name in units)),)
        for i, (row, key) in enumerate(zip(rows, ids, strict=True))
    )
    count = _field_exchange(
        stream,
        blocks,
        coordinates=coordinates,
        quantities=units,
        missing=missing,
        expected_rows=len(rows),
    )
    metadata = tuple(
        (
            row,
            key,
            {name: reason[key] for name, reason in reasons.items() if key in reason},
        )
        for row, key in zip(rows, ids, strict=True)
    )
    return count, metadata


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
