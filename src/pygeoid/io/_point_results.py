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
