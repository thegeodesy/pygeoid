"""Prescribed-potential geoid approximations, STR09/02 revised 2013."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _geoid_height(t_ellipsoid, t_shifted, gamma, H, density, G):
    """Return the first approximation, topographic correction, N70 and N71.

    H is height above the geoid. The supplied shifted
    potential must already be evaluated at the first approximation.
    """
    units = (
        u.m**2 / u.s**2,
        u.m**2 / u.s**2,
        u.m / u.s**2,
        u.m,
        u.kg / u.m**3,
        u.m**3 / u.kg / u.s**2,
    )
    raw = [
        magnitude_in(q, unit)
        for q, unit in zip(
            (t_ellipsoid, t_shifted, gamma, H, density, G), units, strict=True
        )
    ]
    if any(
        np.ma.is_masked(x)
        or np.asarray(x).dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        for x in raw
    ):
        raise ValueError("Invalid quantities")
    t, ts, g, h, rho, k = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in raw)
    )
    if np.any(g <= 0) or np.any(rho <= 0) or np.any(k <= 0):
        raise ValueError("Expected positive gravity, density and G")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        # Scale only once. Neither the density product nor H² necessarily
        # fits the range of a float even when the final correction does.
        (km, ke), (rm, re), (hm, he), (gm, ge) = map(np.frexp, (k, rho, h, g))
        correction = np.ldexp(2 * np.pi * km * rm * hm * hm / gm, ke + re + 2 * he - ge)
        if np.any((h != 0) & (correction == 0)):
            raise ValueError("Unrepresentable topographic correction")
        return (
            t / g * u.m,
            correction * u.m,
            (t / g - correction) * u.m,
            (ts / g - correction) * u.m,
        )
