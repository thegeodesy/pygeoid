"""Signed shared responses through the existing topographic interpolator."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from pygeoid.models._topographic_samples import _topographic_samples


class _RasterModes(NamedTuple):
    nominal: u.Quantity
    missing: np.ndarray
    responses: Mapping[str, u.Quantity]


def _raster_modes(
    latitudes,
    longitudes,
    heights,
    latitude,
    longitude,
    *,
    registration,
    periodic,
    missing,
    modes,
):
    """Sample heights and signed source mode rasters on identical support.

    Supply one length-quantity raster per source ID, in the original
    axis order and shape of heights. Each mode is a signed height response
    per source amplitude, not a standard error for independent nodes.
    The same existing bilinear operator acts on each raster separately at
    fixed query coordinates. All responses retain query shape and order
    with a distinct missing mask; unavailable samples have NaN values.

    For node registration, a periodic longitude axis must include the
    duplicate seam and equal nominal/response values and masks there.
    For cell (pixel) registration, supply explicit cell-centre axes as
    interpolation nodes. No edge extension, cell average or periodic
    inference from cell-centre coordinates is supported. At exact grid
    corners/lines, masked nodes with zero weight do not contribute.
    Unknown active values are refused, not converted to zero. Only a
    mapping of explicit shared responses is returned; no global node
    covariance or sample-by-node weight matrix is formed.
    """
    if (
        registration not in ("node", "cell", "pixel")
        or type(periodic) is not bool
        or (registration != "node" and periodic)
    ):
        raise ValueError("Unsupported raster registration or periodic policy")
    if (
        not isinstance(modes, Mapping)
        or not modes
        or any(not isinstance(k, str) or not k.strip() for k in modes)
    ):
        raise ValueError("Supply explicit labelled raster response modes")

    def sample(values):
        with np.errstate(over="raise", invalid="raise"):
            result, absent = _topographic_samples(
                latitudes,
                longitudes,
                values,
                latitude,
                longitude,
                registration="node",
                periodic=periodic,
                missing=missing,
            )
        if not np.isfinite(result.m_as(u.m)[~absent]).all():
            raise ValueError("Unrepresentable active raster response")
        return result, absent

    nominal, mask = sample(heights)
    responses = {}
    for source, field in modes.items():
        response, absent = sample(field)
        if not np.array_equal(mask, absent):
            raise ValueError("Changed raster response support")
        responses[source] = response
    return _RasterModes(nominal, mask.copy(), MappingProxyType(responses))
