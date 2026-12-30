"""Planar terrain weights for local reductions."""

import numpy as np
from thegeodesy import numerics, u
from thegeodesy.metrology import magnitude_in


def _metres(length):
    if not isinstance(length, u.Quantity):
        raise TypeError("Supply a quantity in the shared registry")
    raw = np.asarray(length.magnitude)
    if raw.dtype.kind not in "iuf" or np.ma.is_masked(length.magnitude):
        raise ValueError("Supply unmasked real lengths")
    x = np.asarray(magnitude_in(length.astype(np.float64), u.m))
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

    FloatingPointError
        If the geometric calculation overflows or underflows float64.

    Notes
    -----
    ``thegeodesy.numerics.planar_kernel`` evaluates the geometric
    factor :math:`r^{-3}=(x^2+y^2)^{-3/2}` or its mean over the cell.

    References
    ----------
    Hirt C et al. (2011). J Geod 85, 519–538, Sects. 4.5 and 4.7.
    doi:10.1007/s00190-011-0451-5.

    Examples
    --------
    >>> from pygeoid.reductions import terrain_kernel
    >>> from thegeodesy import u
    >>> float(terrain_kernel(300 * u.cm, 4 * u.m).m_as(u.m**-3))
    0.008
    """
    x, y = _metres(east), _metres(north)
    lengths = None if cell is None else _metres(cell)

    weight = numerics.planar_kernel(x, y, kernel="inverse_cube", cell=lengths)
    return weight / u.m**3
