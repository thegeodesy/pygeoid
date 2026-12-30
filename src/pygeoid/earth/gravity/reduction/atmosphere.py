"""Calculate atmospheric correction for the gravity anomalies."""

from collections.abc import Callable

import numpy as np
from astropy.utils.masked import Masked as _Masked
from thegeodesy import earth as _earth
from thegeodesy import gravity as _gravity
from thegeodesy import u as _shared

from pygeoid.conventions import units as u
from pygeoid.conventions.constants import G
from pygeoid.reductions._atmosphere import _grs80_mgal, _pz90_mgal, _wenzel_mgal


@u.quantity_input
def ussa76_density(alt_arr: u.km = 0.0 * u.km) -> u.kg / u.m**3:
    r"""Return air density from the lower U.S. Standard Atmosphere, 1976.

    Parameters
    ----------
    alt_arr : ~pygeoid.conventions.units.Quantity, optional
        Geopotential height above mean sea level, as a scalar or array
        of lengths. The default is sea level. The supplied height enters
        the layer equations directly, without a geometric conversion.

    Returns
    -------
    ~pygeoid.conventions.units.Quantity
        Density in kg/m³. Scalar inputs give a one-element array.
        Arrays retain their shape. Masked heights remain masked and
        missing values propagate as NaN.

    Raises
    ------
    ValueError
        If any height exceeds 84,852 m.

    Notes
    -----
    The lower model spans -5,000 to 84,852 m [USSA76]_. PyGeoid uses the
    printed base pressures, so density can jump slightly just above a
    layer boundary. The lower layer supplies the boundary value.
    Below -5,000 m the historical extrapolation continues the first
    layer with :math:`T = 288.15 - 0.0065 H` in kelvin for H in metres.
    Hydrostatic balance and the gas law give
    :math:`\rho \propto T^{g_0 M_0/(0.0065 R^*)-1}`.
    These extrapolated values lie outside the standard.

    References
    ----------
    .. [USSA76] NOAA, NASA and USAF (1976). U.S. Standard Atmosphere, 1976.
       NOAA-S/T 76-1562, NASA-TM-X-74335, equations (23), (33a), (33b)
       and (42), Table I. https://ntrs.nasa.gov/citations/19770009539

    The original PyGeoid implementation was derived from
    https://github.com/mattljc/atmosphere-py.

    Examples
    --------
    >>> from pygeoid.conventions import units as u
    >>> from pygeoid.earth.gravity.reduction.atmosphere import ussa76_density
    >>> ussa76_density([0, 11] * u.km).value.round(5).tolist()
    [1.225, 0.36392]
    """
    if alt_arr.dtype.kind not in "iuf":
        raise ValueError("Expected real geopotential heights")
    # Promote before converting units to avoid overflow in float16 and
    # to keep rounding in kilometre inputs from changing the layer.
    altitude = alt_arr.astype(np.result_type(alt_arr.dtype, np.float64), copy=False)
    heights = np.atleast_1d(altitude.to_value(u.m))
    mask = getattr(heights, "mask", None)
    if mask is not None:
        heights = heights.filled(0)
    if np.any(heights > 84852):
        raise ValueError("Geopotential height exceeds 84852 m")

    # Preserve missing values and the legacy extension below the model.
    missing = np.isnan(heights) | np.isneginf(heights)
    below = (heights < -5000) & ~missing
    bounded = np.where(missing, 0, np.maximum(heights, -5000))
    density = _earth.ussa76_density(bounded * _shared.m, tabulated_pressure=True)
    values = density.m_as(_shared.kg / _shared.m**3)
    if np.any(below):
        exponent = 9.80665 * 28.9644 / (0.0065 * 8314.32) - 1
        ratio = (288.15 - 0.0065 * heights[below]) / 320.65
        values[below] *= ratio**exponent

    values[missing] = np.nan
    result = values * u.kg / u.m**3
    return result if mask is None else _Masked(result, mask=mask)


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
        A scalar density specifies a uniform atmosphere.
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
        Equal heights give zero for finite densities. A masked height
        or density masks the correction.

    Raises
    ------
    ~astropy.units.UnitConversionError
        If the returned densities have incompatible units.
    ValueError
        If distinct sample heights produce indistinguishable radii or
        the density shape does not match the height grid.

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
    mass above that height. The mass integral uses increasing radii.
    To allow for unit conversion, heights within twice the relative
    machine precision of binary64 are treated as equal.
    Reversing the limits gives a signed integral evaluated at the
    original station radius.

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
    # Form the grid in double precision even if the station height is
    # float32. Keep the radii independent of any in-place callback edits.
    masked = getattr(height, "mask", False) | getattr(height_max, "mask", False)
    start = _promote(getattr(height, "unmasked", height))
    stop = _promote(getattr(height_max, "unmasked", height_max))
    heights = np.linspace(start, stop, samples)
    reference_radius = 6_378_000 * u.m
    station = (reference_radius + start).to_value(u.m)
    radii = (reference_radius + heights).to_value(u.m)

    profile = density_function(_Masked(heights, mask=True) if masked else heights)
    if not isinstance(profile, u.Quantity):
        raise u.UnitConversionError("Expected a density in mass per volume")
    values = _promote(profile).to_value(u.kg / u.m**3)
    density = np.broadcast_to(np.asarray(values), radii.shape)
    if masked or np.any(getattr(values, "mask", False)):
        return _Masked(0 * u.mGal, mask=True)

    # Allow rounding in equivalent lengths expressed in different units.
    lower, upper = start.to_value(u.m), stop.to_value(u.m)
    if np.isnan(density).any() or np.isnan(lower) or np.isnan(upper):
        result = np.nan * u.mGal
    elif radii.size < 2 or np.isclose(
        lower, upper, rtol=2 * np.finfo(float).eps, atol=0
    ):
        result = 0 * u.mGal
    else:
        result = _shell_correction(radii, density, station, reverse=upper < lower)
    if any(isinstance(q, _Masked) for q in (height, height_max, profile)):
        return _Masked(result, mask=False)
    return result


def _promote(quantity):
    """Convert real quantities to at least binary64 before scaling units."""
    if quantity.dtype.kind not in "iuf":
        raise ValueError("Expected real heights and densities")
    return quantity.astype(np.result_type(quantity.dtype, np.float64), copy=False)


def _shell_correction(radii, density, station, *, reverse):
    """Integrate SI samples and evaluate the correction at the station."""

    # A reversed integration interval changes the sign of the mass.
    if reverse:
        radii, density = radii[::-1], density[::-1]
    shell = _gravity.shell_mass(radii * _shared.m, density * _shared.kg / _shared.m**3)
    correction = _gravity.mass_correction(
        -shell.mass if reverse else shell.mass,
        evaluation_radius=station * _shared.m,
        gravitational_constant=G.si.value * _shared.m**3 / (_shared.kg * _shared.s**2),
    )
    return correction.m_as(_shared.mGal) * u.mGal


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
