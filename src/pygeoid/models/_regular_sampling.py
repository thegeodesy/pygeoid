"""Explicit opt-in ring dispatch, with the ordinary paired fallback."""

import numpy as np
from thegeodesy import gravity, u
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

from ._rectangular_field import _rectangular_field


def _regular_sampling(
    model,
    latitude,
    longitude,
    height,
    *,
    opt_in,
    ellipsoid,
    frame,
    epoch,
    tide_system,
    mask,
    block_size,
):
    """Yield tagged ring or paired blocks; never infer a missing convention."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError("Expected positive block size")
    if type(opt_in) is not bool:
        raise ValueError("Explicit opt-in required")

    def paired():
        for ids, result, missing in _rectangular_field(
            model,
            latitude,
            longitude,
            height,
            ellipsoid=ellipsoid,
            frame=frame,
            epoch=epoch,
            tide_system=tide_system,
            mask=mask,
            block_size=block_size,
        ):
            yield "paired", ids, result, missing

    if (
        not opt_in
        or not hasattr(gravity, "evaluate_harmonic_rings")
        or np.ndim(height.magnitude) != 0
        or np.ma.is_masked(mask)
        or np.asarray(mask).dtype != bool
        or np.any(mask)
    ):
        yield from paired()
        return
    from thegeodesy.numerics import longitude_count

    if (
        model.frame is None
        or model.frame != frame
        or model.body != ellipsoid.body
        or tide_system is None
        or model.tide_system != tide_system
        or not isinstance(epoch, Epoch)
        or any(np.ma.is_masked(x.magnitude) for x in (latitude, longitude, height))
        or np.ndim(latitude.magnitude) != 1
        or np.ndim(longitude.magnitude) != 1
        or not len(latitude)
        or not len(longitude)
        or np.shape(mask) != (len(latitude), len(longitude))
    ):
        raise ValueError("Incompatible ring conventions")
    if len(longitude) > block_size:
        yield from paired()
        return
    try:
        longitude_count(magnitude_in(longitude, u.rad))
    except ValueError:
        yield from paired()
        return
    for i, y in enumerate(latitude):
        result = gravity.evaluate_harmonic_rings(
            model.coefficients,
            y[None],
            longitude,
            height,
            ellipsoid=ellipsoid,
            gm=model.gm,
            reference_radius=model.radius,
            block_size=1,
        )
        ids = np.arange(i * len(longitude), (i + 1) * len(longitude))
        yield "ring", ids, result, np.zeros(len(ids), bool)
