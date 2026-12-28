"""Spherical kernels for geoid height and vertical deflection."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _values(value, unit):
    if not isinstance(value, u.Quantity):
        raise TypeError("Supply a quantity in the shared registry")
    raw = np.asarray(value.magnitude)
    if raw.dtype.kind not in "iuf" or np.ma.is_masked(value.magnitude):
        raise ValueError("Supply unmasked real values")
    x = np.asarray(magnitude_in(value.astype(float), unit))
    if not np.all(np.isfinite(x)):
        raise ValueError("Supply finite values")
    return x


def _angle(distance, *, cap=False):
    psi = _values(distance, u.rad)
    # Conversion from e.g. arcminutes can round the antipode up one ulp.
    if distance.units != u.rad:
        psi = np.where(abs(psi - np.pi) <= np.spacing(np.pi), np.pi, psi)
    if np.any((psi < 0) | (psi > np.pi)):
        raise ValueError("Spherical distance must be in [0, 180] degrees")
    if cap:
        if psi.ndim:
            raise ValueError("Supply a scalar angular radius")
        return float(psi)
    if np.any(psi == 0):
        raise ValueError("The point kernel is singular at zero distance")
    return psi


def _stokes(psi):
    s = np.sin(psi / 2)
    return 1 + 1 / s - 6 * s - np.cos(psi) * (5 + 3 * np.log(s * (1 + s)))


def stokes_kernel(spherical_distance):
    r"""Evaluate the dimensionless Stokes function on a sphere.

    Parameters
    ----------
    spherical_distance : pint.Quantity
        Angular separation in (0, 180] degrees, scalar or array.

    Returns
    -------
    float or numpy.ndarray
        Point kernel in the input shape. For :math:`s=\sin(\psi/2)`,
        :math:`S=1+1/s-6s-\cos\psi [5+3\log(s+s^2)]`.
        The kernel diverges as :math:`2/\psi` at coincidence.

    Raises
    ------
    TypeError, ValueError
        For missing units, invalid angles or a singular point.

    References
    ----------
    Heiskanen WA, Moritz H (1967). Physical geodesy. Freeman.
    Hirt C et al. (2011). J Geod 85, 519–538. doi:10.1007/s00190-011-0451-5.

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.bvp import stokes_kernel
    >>> round(float(stokes_kernel(180 * u.deg)), 6)
    3.079442
    """
    return _stokes(_angle(spherical_distance))


def _vening(psi):
    s = np.sin(psi / 2)
    c = np.where(psi == np.pi, 0.0, np.cos(psi / 2))
    # Rationalise (1-s)/sin(psi) for separations close to the antipode.
    return c * (
        -0.5 / s**2 - 6 - 1.5 / (s * (1 + s)) + 2 * s * (8 + 3 * np.log(s * (1 + s)))
    )


def vening_meinesz_kernel(spherical_distance):
    r"""Evaluate the Vening Meinesz derivative for vertical deflection.

    Parameters
    ----------
    spherical_distance : pint.Quantity
        Angular separation in (0, 180] degrees, scalar or array.

    Returns
    -------
    float or numpy.ndarray
        :math:`dS/d\psi` per radian in the input shape, before the
        azimuth factors. Its leading term at the origin is
        :math:`-2/\psi^2` and its value at the antipode is zero.

    References
    ----------
    Hirt C et al. (2011). J Geod 85, 519–538, Sect. 4.3.1.
    doi:10.1007/s00190-011-0451-5.
    """
    return _vening(_angle(spherical_distance))


def inverse_vening_meinesz_kernel(spherical_distance):
    r"""Evaluate the inverse Vening Meinesz kernel for gravity anomalies.

    Parameters
    ----------
    spherical_distance : pint.Quantity
        Angular separation in (0, 180] degrees, scalar or array.

    Returns
    -------
    float or numpy.ndarray
        Angular derivative per radian before projection, in the input
        shape. For :math:`s=\sin(\psi/2)` this is the derivative of
        :math:`1/s+3\log s-\log(1+s)` with respect to distance.

    References
    ----------
    Hirt C et al. (2011). J Geod 85, 519–538, Eq. (50).
    doi:10.1007/s00190-011-0451-5.
    """
    psi = _angle(spherical_distance)
    s = np.sin(psi / 2)
    c = np.where(psi == np.pi, 0.0, np.cos(psi / 2))
    return 0.5 * c * (-1 / s**2 + (3 + 2 * s) / (s * (1 + s)))
