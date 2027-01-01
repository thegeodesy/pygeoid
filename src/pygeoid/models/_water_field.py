"""Evaluate a caller-specified inverse load at paired angular sites."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import synthesis

from ._gravity import _ids
from ._low_degree import _valid_month
from ._model import GravityModel, _label
from ._water_height import _water_height


def _water_field(model, latitude, longitude, *, ids, mask, block_size, **load):
    """Return selected reference identity, labelled water heights and mask."""
    identity, h = _water_height(model, **load)
    y, x = (magnitude_in(q, u.rad) for q in (latitude, longitude))
    ids = _ids(ids)
    missing = np.asarray(mask)
    if (
        np.shape(y) != (len(ids),)
        or np.shape(x) != np.shape(y)
        or np.ma.is_masked(mask)
        or missing.dtype != bool
        or missing.shape != np.shape(y)
    ):
        raise ValueError("Invalid water field support")
    return (
        identity,
        ids,
        np.where(missing, np.nan, synthesis(h, y, x, block_size=block_size)) * u.m,
        missing.copy(),
    )


def _monthly_water_field(
    rows, latitude, longitude, *, ids, block_size, body, tide_system, **load
):
    """Yield samples of supplied monthly coefficient anomalies, one at a time.

    Each row is (month, anomaly model or None, site mask or None).
    Use a text label or (year, month) as in the dated reference series.
    All live models share one expansion and physical convention. Gaps
    have neither values nor a mask; no reference subtraction is repeated.
    The existing inverse load requires thegeodesy 0.0.22.
    """
    ids = _ids(ids)
    _label(body)
    _label(load["reference_identity"])
    if (
        load["complete"] is not True
        or tide_system is None
        or latitude.shape != (len(ids),)
        or longitude.shape != (len(ids),)
    ):
        raise ValueError("Invalid monthly water field convention or support")
    seen = set()
    convention = None
    for month, model, mask in rows:
        if not _valid_month(month):
            _label(month)
        if month in seen:
            raise ValueError("Duplicate month")
        seen.add(month)
        if model is None:
            if mask is not None:
                raise ValueError("Gap month cannot have a site mask")
            yield month, load["reference_identity"], ids, None, None
            continue
        if (
            not isinstance(model, GravityModel)
            or model.body != body
            or model.tide_system != tide_system
        ):
            raise ValueError("Inconsistent monthly water field convention")
        signature = (
            model.gm,
            model.radius,
            model.frame,
            model.first_degree,
            model.degree,
            tuple(sorted(model.errors)),
        )
        if convention is not None and convention != signature:
            raise ValueError("Inconsistent monthly expansion")
        convention = signature
        yield (
            month,
            *_water_field(
                model,
                latitude,
                longitude,
                ids=ids,
                mask=mask,
                block_size=block_size,
                **load,
            ),
        )
