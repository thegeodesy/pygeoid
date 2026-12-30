"""Calculate atmospheric correction for the gravity anomalies."""

from collections.abc import Callable

import numpy as np

try:
    from scipy.integrate import trapezoid as trapz
except Exception:
    from numpy import trapz
from pygeoid.conventions import units as u
from pygeoid.conventions.constants import G
from pygeoid.reductions._atmosphere import _grs80_mgal, _pz90_mgal, _wenzel_mgal


@u.quantity_input
def ussa76_density(alt_arr: u.km = 0.0 * u.km) -> u.kg / u.m**3:
    """Return atmospheric density from USSA76 model.

    Refer to the following document (2 doc codes) for details of this model:
        NOAA-S/T 76-1562
        NASA-TM-X-74335

    All assumptions are the same as those in the source documents.

    Derived from: https://github.com/mattljc/atmosphere-py

    Parameters
    ----------
    alt_arr : ~pygeoid.conventions.units.Quantity
        Altitude above sea level.

    """
    # Constants
    g0 = 9.80665 * u.m / u.s**2
    Rstar = 8.31432e3 * u.newton * u.m / u.kilomole / u.K

    # Model Parameters
    altitude_max = 84852 * u.m
    base_alt = np.array([0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0]) * u.km
    base_lapse = np.array([-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0]) * u.K / u.km
    base_temp = (
        np.array([288.15, 216.65, 216.650, 228.650, 270.650, 270.650, 214.650]) * u.K
    )
    base_press = (
        np.array([1.01325e3, 2.2632e2, 5.4748e1, 8.6801, 1.1090, 6.6938e-1, 3.9564e-2])
        * u.mbar
    )
    M0 = 28.9644 * u.kg / u.kilomole

    # Initialize Outputs
    alt_arr = np.atleast_1d(alt_arr)
    dens_arr = np.zeros(alt_arr.size) * u.kg / u.m**3

    for idx in range(alt_arr.size):
        alt = alt_arr[idx]
        if alt > altitude_max:
            msg = f"Altitude exceeds the model: h > hmax = {altitude_max} m"
            raise ValueError(msg)

        # Figure out base height
        if alt <= 0.0:
            base_idx = 0
        elif alt > base_alt[-1]:
            base_idx = len(base_alt) - 1
        else:
            base_idx = np.searchsorted(base_alt, alt, side="left") - 1

        alt_base = base_alt[base_idx]
        temp_base = base_temp[base_idx]
        lapse_base = base_lapse[base_idx]
        press_base = base_press[base_idx]

        temp = temp_base + lapse_base * (alt_arr[idx] - alt_base)
        if lapse_base == 0.0:
            press = press_base * np.exp(
                -g0 * M0 * (alt_arr[idx] - alt_base) / Rstar / temp_base
            )
        else:
            press = press_base * (temp_base / temp) ** (g0 * M0 / Rstar / lapse_base)

        dens_arr[idx] = press * M0 / Rstar / temp

    return dens_arr


@u.quantity_input
def iag_atm_corr_sph(
    density_function: Callable[[u.Quantity], u.Quantity],
    height: u.m,
    height_max: u.m,
    samples=10_000,
) -> u.mGal:
    r"""Return the spherical atmospheric correction to add to a gravity anomaly.

    Parameters
    ----------
    density_function : callable
        Receives all sample heights as a one-dimensional length quantity
        and returns the corresponding densities in kg/m³ or equivalent units.
    height : ~pygeoid.conventions.units.Quantity
        Scalar station height above sea level, in metres or equivalent units.
    height_max : ~pygeoid.conventions.units.Quantity
        Scalar height of the top of the model atmosphere above sea level,
        in metres or equivalent units. Use a height at or above the station.
    samples : int, optional
        Number of equally spaced heights including both endpoints.
        Use at least two. The default is 10,000.

    Returns
    -------
    ~pygeoid.conventions.units.Quantity
        Scalar correction in mGal, positive for a positive mass above the station.

    Raises
    ------
    ~astropy.units.UnitConversionError
        If the returned densities have incompatible units.

    Notes
    -----
    The normal field includes the whole atmosphere inside the reference
    sphere. In a spherically layered atmosphere only mass below the station
    contributes to its inward attraction. The IAG correction accounts for
    the difference [1]_.

    PyGeoid uses a sea-level radius :math:`R = 6378\,\mathrm{km}`.
    A layer at height :math:`z` has mass
    :math:`\mathrm{d}M = 4\pi (R+z)^2 \rho(z)\,\mathrm{d}z`.
    Integrating above the station at height :math:`h` and evaluating the
    correction at the station radius gives

    .. math::

        \delta g_\mathrm{atm} = \frac{4\pi G}{(R+h)^2}
        \int_h^{h_\mathrm{max}} \rho(z)(R+z)^2\,\mathrm{d}z .

    Here :math:`G` is the gravitational constant. The trapezoidal rule
    uses the supplied density profile up to ``height_max`` and omits all
    mass above that height.

    References
    ----------
    .. [1] Trojanowicz, M., Kasprzak, M. and Jaworska, K. (2024).
       Determination of the Topography-Bounded Atmospheric Gravity Correction
       for the Area of Poland. Artificial Satellites, 59(2), equations (2)–(4)
       and (15). https://doi.org/10.2478/arsa-2024-0005

    Examples
    --------
    Use a synthetic layer of uniform density from sea level to 10 km.

    >>> import numpy as np
    >>> from pygeoid.conventions import units as u
    >>> from pygeoid.earth.gravity.reduction.atmosphere import iag_atm_corr_sph
    >>> def uniform(heights):
    ...     return np.ones(heights.shape) * u.kg / u.m**3
    >>> correction = iag_atm_corr_sph(uniform, 0 * u.m, 10 * u.km)
    >>> print(f"{correction:.6f}")
    0.840033 mGal
    """
    reference_radius = 6_378_000 * u.m
    heights = np.linspace(height, height_max, samples)
    layer_radii = reference_radius + heights
    integrand = density_function(heights) * layer_radii**2
    mass = 4 * np.pi * trapz(integrand.to_value(u.kg / u.m), heights.to_value(u.m))

    return G * (mass * u.kg) / (reference_radius + height) ** 2


@u.quantity_input
def grs80_atm_corr_interp(height: u.m, kind: str = "linear") -> u.mGal:
    """Interpolate the GRS 80 correction to add to measured gravity.

    Parameters
    ----------
    height : ~pygeoid.conventions.units.Quantity
        Scalar or array of heights above sea level. The selected method
        extrapolates outside the tabulated range of 0 to 40 km.
    kind : str or int, optional
        Specifies the kind of interpolation as a string
        ('linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic'
        where 'zero', 'slinear', 'quadratic' and 'cubic' refer to a spline
        interpolation of zeroth, first, second or third order) or as an
        integer specifying the order of the spline interpolator to use.
        Default is 'linear'.

    Returns
    -------
    ~pygeoid.conventions.units.Quantity
        Atmospheric correction in mGal with the input shape.

    See Also
    --------
    pygeoid.reductions.grs80_atmospheric_correction : Pint interface.

    References
    ----------
    - Moritz, H. (1980). Geodetic reference system 1980.
      Bulletin Geodesique, 54(3), 395-405.

    """
    return _grs80_mgal(height.to("m").value, kind) * u.mGal


@u.quantity_input
def wenzel_atm_corr(height: u.m) -> u.mGal:
    """Return Wenzel's atmospheric correction to add to measured gravity.

    Parameters
    ----------
    height : ~pygeoid.conventions.units.Quantity
        Scalar or array of heights above sea level, including negative values.

    Returns
    -------
    ~pygeoid.conventions.units.Quantity
        Atmospheric correction in mGal with the input shape.

    See Also
    --------
    pygeoid.reductions.wenzel_atmospheric_correction : Pint interface.

    References
    ----------
    - Wenzel, H. G. (1985). Hochauflösende Kugelfunktionsmodelle für das
      Gravitationspotential der Erde. Wissenschaftliche Arbeiten der
      Fachrichtung Vermessungswesen der Universität Hannover, 137.
    """
    return _wenzel_mgal(height.to("m").value) * u.mGal


@u.quantity_input
def pz90_atm_corr(height: u.m) -> u.mGal:
    """Return the PZ-90 atmospheric term to add to a gravity anomaly.

    Parameters
    ----------
    height : ~pygeoid.conventions.units.Quantity
        Scalar or array of heights above sea level.

    Returns
    -------
    ~pygeoid.conventions.units.Quantity
        Atmospheric correction in mGal with the input shape. Negative
        heights give NaN and raise a warning under default NumPy settings.

    See Also
    --------
    pygeoid.reductions.pz90_atmospheric_correction : Pint interface.
    """
    return _pz90_mgal(height.to("km").value) * u.mGal
