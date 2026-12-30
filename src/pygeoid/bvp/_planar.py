"""Inner-zone planar point and rectangular cell weights."""

import numpy as np
from thegeodesy import numerics, u

from ._kernels import _values

_SCALE = {
    "stokes": 2,
    "hotine": 2,
    "eotvos": 2,
    "green-molodensky": 6,
    "tidal-displacement": np.sqrt(2),
    "gravity-otl": -0.5,
}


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

    FloatingPointError
        If the geometric calculation overflows or underflows float64.

    Notes
    -----
    With :math:`r=\sqrt{x^2+y^2}`, scalar weights are :math:`c/r`
    for :math:`c=2,2,2,6,\sqrt{2},-1/2` in the order given above.
    The source gradient of :math:`1/r` gives the north and east
    weights :math:`-2(y,x)/r^3` after reordering and scaling.
    ``thegeodesy.numerics.planar_kernel`` evaluates the geometry,
    including the finite central cell mean of :math:`1/r`.
    This planar approximation applies to nearby cells.

    References
    ----------
    Hirt C et al. (2011). J Geod 85, 519–538, Sects. 4.1, 4.3 and 4.7.
    doi:10.1007/s00190-011-0451-5.

    Examples
    --------
    >>> from pygeoid.bvp import planar_kernel
    >>> from thegeodesy import u
    >>> float(planar_kernel(300 * u.cm, 4 * u.m).m_as(u.m**-1))
    0.4
    """
    x, y = _values(east, u.m), _values(north, u.m)
    lengths = None if cell is None else _values(cell, u.m)

    if kernel in ("vening-meinesz", "inverse-vening-meinesz"):
        gx, gy = numerics.planar_kernel(x, y, kernel="gradient", cell=lengths)
        return 2 * gy / u.m**2, 2 * gx / u.m**2
    if kernel not in _SCALE:
        raise ValueError("Unknown planar kernel")

    weight = numerics.planar_kernel(x, y, kernel="inverse_distance", cell=lengths)
    return _SCALE[kernel] * weight / u.m
