"""Locate decoded point rows on an explicitly declared reference surface."""

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import paired_sites
from thegeodesy.metrology import magnitude_in

from ._point_rows import _PointRow


def _point_sites(rows, *, ellipsoid, frame, epoch, missing_height):
    """Return original ordered rows and uniquely labelled sites.

    Supply missing_height as None to reject omissions, or a scalar length
    quantity. Source row numbers define evaluation IDs, not station names.
    """
    rows = tuple(rows)
    if not rows or any(not isinstance(row, _PointRow) for row in rows):
        raise ValueError("Expected decoded point rows")
    ids = tuple(str(row.row) for row in rows)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source row number")
    if missing_height is not None:
        raw = magnitude_in(missing_height, u.m)
        if (
            np.ma.is_masked(raw)
            or np.asarray(raw).dtype.kind not in "fiu"
            or np.ndim(raw)
            or not np.isfinite(raw)
        ):
            raise ValueError("Expected finite real scalar missing height")
        missing_height = float(raw)
    if missing_height is None and any(row.height is None for row in rows):
        raise ValueError("Missing height requires explicit policy")
    names = tuple(
        row.identifier if row.identifier is not None else key
        for row, key in zip(rows, ids, strict=True)
    )
    points = paired_sites(
        names,
        [r.latitude for r in rows] * u.deg,
        [r.longitude for r in rows] * u.deg,
        [missing_height if r.height is None else r.height for r in rows] * u.m,
        ellipsoid=ellipsoid,
        frame=frame,
        epoch=epoch,
    )
    return rows, FieldSites(dict(zip(ids, points, strict=True)))
