"""Signed topographic slab removal and restoration."""

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.gravity import slab_attraction
from thegeodesy.metrology import Quantity, magnitude_in, propagate


def _topographic_slab(
    anomaly,
    height,
    *,
    land_density,
    submerged_density,
    gravitational_constant,
    mask,
    restore,
):
    """Return corrected anomaly and valid mask.

    True mask marks missing sites. Negative height uses submerged density
    contrast, positive uses land density; at zero the nominal attraction
    vanishes, but uncertain heights use the explicit positive-side slope
    only if the densities agree. Rock/water slab only, no separate ice layer.
    """
    h = height if isinstance(height, Quantity) else Quantity.exact(height)
    a = anomaly if isinstance(anomaly, Quantity) else Quantity.exact(anomaly)
    x = np.asarray(h.nominal.m_as(u.m))
    y = np.asarray(a.nominal.m_as(u.m / u.s**2))
    if np.ma.is_masked(mask):
        raise ValueError("Ambiguous missing mask")
    mask = np.asarray(mask)
    if (
        x.shape != y.shape
        or mask.shape != x.shape
        or mask.dtype != bool
        or type(restore) is not bool
    ):
        raise ValueError("Incompatible heights, anomalies or mask")
    density_unit = u.kg / u.m**3
    land = np.asarray(magnitude_in(land_density, density_unit))
    water = np.asarray(magnitude_in(submerged_density, density_unit))
    if (
        any(np.ma.is_masked(v.magnitude) for v in (land_density, submerged_density))
        or land.dtype.kind not in "fiu"
        or water.dtype.kind not in "fiu"
        or land.ndim
        or water.ndim
        or not np.isfinite([land, water]).all()
        or min(land, water) < 0
    ):
        raise ValueError("Expected nonnegative scalar density contrasts")
    rho = np.where(x < 0, water, land) * density_unit
    boundary = ((x == 0) & ~mask).ravel()
    if (
        land != water
        and boundary.any()
        and any(effects[boundary].count_nonzero() for effects in h.responses.values())
    ):
        raise ValueError("Undefined two-sided uncertainty response at zero height")
    safe = np.where(mask, 0, x) * u.m
    correction = slab_attraction(
        safe, density_contrast=rho, gravitational_constant=gravitational_constant
    )
    slope = (
        slab_attraction(
            np.ones_like(x) * u.m,
            density_contrast=rho,
            gravitational_constant=gravitational_constant,
        )
        / u.m
    )
    # Propagate the signed local derivative in metres, suppressing missing rows.
    slope = np.where(mask, 0, slope.magnitude) * slope.units
    response = propagate(
        correction, (h.to(u.m), diags(np.atleast_1d(slope.magnitude).ravel()))
    )
    return (a + response if restore else a - response), ~mask
