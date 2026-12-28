"""Inner-zone planar point and rectangular cell weights."""

import numpy as np
from thegeodesy import u

from ._kernels import _values

_SCALE = {
    "stokes": 2,
    "hotine": 2,
    "eotvos": 2,
    "green-molodensky": 6,
    "tidal-displacement": np.sqrt(2),
    "gravity-otl": -0.5,
}


def _edge(a, b, offset, width):
    """Integrate 1/r along an edge. Omit a singular zero-flux edge."""
    d = np.abs(offset)
    crosses = (a <= 0) & (b >= 0)
    # On a single side of the axis subtract the logarithms with log1p.
    # Across it, use asinh to avoid cancellation at small offset.
    ra, rb = np.hypot(a, d), np.hypot(b, d)
    near, far = np.minimum(abs(a), abs(b)), np.maximum(abs(a), abs(b))
    diff = width * (1 + (far + near) / (ra + rb))
    side = np.log1p(diff / np.where(crosses, 1, near + np.minimum(ra, rb)))
    divisor = np.where((d == 0) | ~crosses, 1, d)
    cross = np.arcsinh(b / divisor) - np.arcsinh(a / divisor)
    return np.where(crosses, np.where(d == 0, 0, cross), side), ra, rb


def _edges(x, y, dx, dy):
    """Return the flux and derivative integrals for two parallel edges."""
    a, b = x - dx / 2, x + dx / 2
    low, ac, bc = _edge(a, b, y - dy / 2, dx)
    high, ad, bd = _edge(a, b, y + dy / 2, dx)
    # An edge integral is 2 atanh(dx / (ra + rb)). Use the difference
    # identity away from the singularity to avoid subtracting close values.
    sc, sd = ac + bc, ad + bd
    stable = dx < 0.75 * np.minimum(sc, sd)
    change = -2 * y * dy * (1 / (ac + ad) + 1 / (bc + bd))
    ratio = np.divide(dx * change, sc * sd - dx**2, where=stable, out=np.zeros_like(x))
    delta = np.where(stable, 2 * np.arctanh(ratio), high - low)
    return dy * (low + high) / 2 + y * delta, delta


def planar_kernel(east, north, *, kernel="stokes", cell=None):
    r"""Evaluate a planar gravity kernel at a point or averaged over a cell.

    Parameters
    ----------
    east, north : pint.Quantity
        East and north offsets from the evaluation point, in length units.
        Arrays broadcast together. Supply the centre for a cell.
    kernel : str, optional
        For Stokes (default), Hotine and Eötvös use ``"stokes"``, ``"hotine"``
        or ``"eotvos"``. Other scalar choices are ``"green-molodensky"``,
        ``"tidal-displacement"`` and ``"gravity-otl"``. The last represents
        only the term independent of load Love numbers at zero height.
        Use ``"vening-meinesz"`` or ``"inverse-vening-meinesz"`` for components.
    cell : pint.Quantity, optional
        Positive east–west and north–south lengths, shape (2,).
        Omit for point evaluation.

    Returns
    -------
    pint.Quantity or tuple of pint.Quantity
        Scalar weight in m⁻¹, or north and east weights in m⁻², in the
        broadcast shape. No gravity, density or area factors are included.

    Raises
    ------
    TypeError, ValueError
        For invalid units, kernel or cell, a coincident point or a
        component cell containing or touching the origin.

    Notes
    -----
    With :math:`r=\sqrt{x^2+y^2}`, scalar weights are :math:`c/r`
    for :math:`c=2,2,2,6,\sqrt{2},-1/2` in the order given above.
    The component weights are :math:`-2(y,x)/r^3`. Integrate the flux
    of :math:`(x,y)/r` or the derivatives of :math:`2/r` along the
    boundary and divide by area. This is a local planar approximation
    for nearby cells. Parallel edges use an inverse hyperbolic tangent
    difference away from the singularity.

    References
    ----------
    Hirt C et al. (2011). J Geod 85, 519–538, Sects. 4.1, 4.3 and 4.7.
    doi:10.1007/s00190-011-0451-5.
    """
    x, y = np.broadcast_arrays(_values(east, u.m), _values(north, u.m))
    components = kernel in ("vening-meinesz", "inverse-vening-meinesz")
    if not components and kernel not in _SCALE:
        raise ValueError("Unknown planar kernel")
    if cell is None:
        r = np.hypot(x, y)
        if np.any(r == 0):
            raise ValueError("Coincident point")
        if components:
            return -2 * y / r**3 / u.m**2, -2 * x / r**3 / u.m**2
        return _SCALE[kernel] / r / u.m

    lengths = _values(cell, u.m)
    if lengths.shape != (2,) or np.any(lengths <= 0):
        raise ValueError("Supply two positive cell lengths")
    dx, dy = lengths
    x1, x2 = x - dx / 2, x + dx / 2
    y1, y2 = y - dy / 2, y + dy / 2
    if np.any((x1 == x2) | (y1 == y2)):
        raise ValueError("Cannot resolve cell edges")
    # Allow for round-off in the conversion of a touching boundary.
    if components and np.any(
        (abs(x) <= dx / 2 + 2 * np.spacing(dx))
        & (abs(y) <= dy / 2 + 2 * np.spacing(dy))
    ):
        raise ValueError("A component cell must exclude the origin")

    horizontal, gy = _edges(x, y, dx, dy)
    vertical, gx = _edges(y, x, dy, dx)
    area = dx * dy
    if components:
        return 2 * gy / area / u.m**2, 2 * gx / area / u.m**2
    return _SCALE[kernel] * (horizontal + vertical) / area / u.m
