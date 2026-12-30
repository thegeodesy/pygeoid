"""Topographic reduction in gravity and geoid modelling."""

import numpy as np
from astropy.uncertainty import Distribution as _Distribution
from astropy.utils.masked import Masked as _Masked
from thegeodesy import gravity as _gravity
from thegeodesy import u as _pint

from pygeoid.conventions import units as u
from pygeoid.conventions.constants import G


def _attraction(model, height, density, **geometry):
    """Convert Astropy quantities to Pint while preserving sample axes and masks."""
    if isinstance(height, _Distribution) or isinstance(density, _Distribution):
        # Astropy keeps the sample axis outside the public broadcast shape.
        h = (
            height.distribution
            if isinstance(height, _Distribution)
            else height[..., None]
        )
        rho = (
            density.distribution
            if isinstance(density, _Distribution)
            else density[..., None]
        )
        return _Distribution(_attraction(model, h, rho, **geometry))

    if isinstance(height, _Masked) or isinstance(density, _Masked):
        mask = np.logical_or(
            getattr(height, "mask", False), getattr(density, "mask", False)
        )
        # Hidden values may be non-finite or outside the cap's domain.
        h = np.where(mask, 0, getattr(height, "unmasked", height))
        rho = np.where(mask, 0, getattr(density, "unmasked", density))
        return _Masked(_attraction(model, h, rho, **geometry), mask=mask)

    # Promote before scaling units, which Astropy does in the input dtype.
    h = height.astype(np.result_type(height.dtype, np.float64), copy=False).to_value(
        u.m
    )
    rho = density.astype(
        np.result_type(density.dtype, np.float64), copy=False
    ).to_value(u.kg / u.m**3)
    if not np.size(h) or not np.size(rho):
        return np.empty(np.broadcast_shapes(np.shape(h), np.shape(rho))) * u.mGal
    missing = np.isnan(h) | np.isnan(rho)
    if np.any(missing):
        h, rho = np.where(missing, 0, h), np.where(missing, 0, rho)

    result = model(
        h * _pint.m,
        density_contrast=rho * _pint.kg / _pint.m**3,
        gravitational_constant=G.si.value * _pint.m**3 / (_pint.kg * _pint.s**2),
        **geometry,
    )
    return np.where(missing, np.nan, result.m_as(_pint.mGal)) * u.mGal


@u.quantity_input
def bouguer_plate(height: u.m, density: u.kg / u.m**3 = 2670 * u.kg / u.m**3) -> u.mGal:
    r"""Return the downward attraction of an infinite Bouguer plate.

    Parameters
    ----------
    height : ~astropy.units.Quantity
        Signed height above sea level, convertible to metres.
    density : ~astropy.units.Quantity, optional
        Uniform density, default 2670 kg/m³. Must broadcast with height.

    Returns
    -------
    ~astropy.units.Quantity
        Signed attraction in mGal with the broadcast shape of the inputs.

    Notes
    -----
    The plate attraction is :math:`2\pi G\rho H` [LaFehrPlate]_, where :math:`G` is
    Astropy's configured gravitational constant, :math:`\rho` is density
    and :math:`H` is signed height. Negative heights reverse the sign.

    References
    ----------
    .. [LaFehrPlate] LaFehr, T. R. (1991). An exact solution for the gravity
       curvature (Bullard B) correction. Geophysics 56, 1179–1184.
       https://doi.org/10.1190/1.1443138

    Examples
    --------
    >>> from astropy import units as u
    >>> from pygeoid.earth.gravity.reduction.topography import bouguer_plate
    >>> round(float(bouguer_plate(1 * u.km).value), 1)
    112.0
    """
    return _attraction(_gravity.slab_attraction, height, density)


@u.quantity_input
def spherical_bouguer_cap(
    height: u.m, density: u.kg / u.m**3 = 2670 * u.kg / u.m**3
) -> u.mGal:
    r"""Return the inward attraction of a spherical Bouguer cap.

    Parameters
    ----------
    height : ~astropy.units.Quantity
        Signed height above sea level, convertible to metres and greater than -6371 km.
    density : ~astropy.units.Quantity, optional
        Uniform density, default 2670 kg/m³. Must broadcast with height.

    Returns
    -------
    ~astropy.units.Quantity
        Signed attraction in mGal with the broadcast shape of the inputs.

    Notes
    -----
    The cap spans a surface arc of 166.735 km on a sphere of radius
    6371 km. The calculation uses Astropy's configured gravitational
    constant and continues LaFehr's equation (A-1) [LaFehrCap]_ below sea level.
    Subtract the plate attraction to obtain the Bullard B correction.

    References
    ----------
    .. [LaFehrCap] LaFehr, T. R. (1991). An exact solution for the gravity
       curvature (Bullard B) correction. Geophysics 56, 1179–1184.
       https://doi.org/10.1190/1.1443138

    Examples
    --------
    >>> from astropy import units as u
    >>> from pygeoid.earth.gravity.reduction.topography import spherical_bouguer_cap
    >>> round(float(spherical_bouguer_cap(1 * u.km).value), 1)
    113.1
    """
    return _attraction(
        _gravity.spherical_cap_attraction,
        height,
        density,
        reference_radius=6371 * _pint.km,
        arc_length=166.735 * _pint.km,
        negative_height="continuation",
    )
