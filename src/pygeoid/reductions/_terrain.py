"""Planar terrain weights for local reductions."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _metres(length):
    if not isinstance(length, u.Quantity):
        raise TypeError("Supply a quantity in the shared registry")
    raw = np.asarray(length.magnitude)
    if raw.dtype.kind not in "iuf" or np.ma.is_masked(length.magnitude):
        raise ValueError("Supply unmasked real lengths")
    x = np.asarray(magnitude_in(length.astype(float), u.m))
    if not np.all(np.isfinite(x)):
        raise ValueError("Supply finite lengths")
    return x


def terrain_kernel(east, north, *, cell=None):
    r"""Evaluate the planar inverse-cube terrain weight or its cell mean.

    Parameters
    ----------
    east, north : pint.Quantity
        East and north offsets of the source from the evaluation point
        in length units. Arrays broadcast together.
    cell : pint.Quantity, optional
        Positive east–west and north–south cell lengths, shape (2,).
        Offsets then locate the cell centre. Omit for a point.

    Returns
    -------
    pint.Quantity
        Weight in m⁻³ in the broadcast shape. The terrain correction
        also requires heights, density, area and physical constants.

    Raises
    ------
    TypeError, ValueError
        For invalid lengths, a coincident point or a cell including or
        touching the origin. The inverse cube alone is non-integrable there.

    Notes
    -----
    For nearby cells integrate :math:`r^{-3}=(x^2+y^2)^{-3/2}` with the
    mixed primitive :math:`-r/(xy)` and divide by area. Omit terms of
    one coordinate to avoid singularities along the axes. Rationalise
    both divided differences to retain small, non-zero cell means.

    References
    ----------
    Hirt C et al. (2011). J Geod 85, 519–538, Sects. 4.5 and 4.7.
    doi:10.1007/s00190-011-0451-5.
    """
    x, y = np.broadcast_arrays(abs(_metres(east)), abs(_metres(north)))
    if cell is None:
        r = np.hypot(x, y)
        if np.any(r == 0):
            raise ValueError("Coincident terrain point")
        return r**-3 / u.m**3

    lengths = _metres(cell)
    if lengths.shape != (2,) or np.any(lengths <= 0):
        raise ValueError("Supply two positive cell lengths")
    dx, dy = lengths
    # Treat a clearance within conversion round-off as contact.
    if np.any((x <= dx / 2 + 2 * np.spacing(dx)) & (y <= dy / 2 + 2 * np.spacing(dy))):
        raise ValueError("A terrain cell must exclude the origin")
    if np.any((x + dx / 2 == x - dx / 2) | (y + dy / 2 == y - dy / 2)):
        raise ValueError("Cannot resolve cell edges")

    # Keep the coordinate with larger clearance strictly positive.
    swap = x - dx / 2 < y - dy / 2

    a = np.where(swap, y - dy / 2, x - dx / 2)
    b = np.where(swap, y + dy / 2, x + dx / 2)
    c = np.where(swap, x - dx / 2, y - dy / 2)
    d = np.where(swap, x + dx / 2, y + dy / 2)

    # The first divided difference at z is (a+b) z / (ab D(z)),
    # D(z) = b hypot(a,z) + a hypot(b,z). Rationalise the second
    # difference when its two terms have the same sign.
    def divided(t):
        rc, rd = np.hypot(t, c), np.hypot(t, d)
        direct = (d * rc - c * rd) / np.where(swap, dx, dy)
        same = c > 0
        denom = np.where(same, d * rc + c * rd, 1)
        return rc, rd, np.where(same, t**2 * (c + d) / denom, direct)

    ac, ad, da = divided(a)
    bc, bd, db = divided(b)
    mean = (
        (a + b) / (a * b) * (b * da + a * db) / ((b * ac + a * bc) * (b * ad + a * bd))
    )
    return mean / u.m**3
