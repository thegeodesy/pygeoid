"""Height-dependent atmospheric corrections for gravity observations."""

from importlib.resources import files

import numpy as np
from scipy.interpolate import interp1d
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _height_in(height, unit):
    if not isinstance(height, u.Quantity):
        raise TypeError("Supply a height from the shared unit registry")
    values = height.magnitude
    if np.asarray(values).dtype.kind not in "iuf" or np.ma.is_masked(values):
        raise ValueError("Supply unmasked real heights")

    # Pint treats angles as dimensionless. A length per radian is not
    # a station height, even though it converts numerically to metres.
    if u.Quantity(1, height.units).to_base_units().units != u.m:
        raise ValueError("Cannot convert to a height in length units")

    # Convert to floating point before scaling or squaring integer heights.
    h = np.asarray(magnitude_in(height.astype(float, copy=False), unit))
    if not np.all(np.isfinite(h)):
        raise ValueError("Supply finite heights")
    return h


def _grs80_mgal(metres, kind):
    table = files(__package__).joinpath("data", "IAG_atmosphere_correction_table.txt")
    with table.open("r", encoding="utf-8") as stream:
        km, correction = np.loadtxt(stream, unpack=True, delimiter=",", skiprows=4)

    interpolate = interp1d(
        km * 1000,
        correction,
        kind=kind,
        fill_value="extrapolate",
        assume_sorted=True,
    )
    return interpolate(metres)


def _wenzel_mgal(metres):
    return 0.874 - 9.9e-5 * metres + 3.56e-9 * metres**2


def _pz90_mgal(kilometres):
    return 0.87 * np.exp(-0.116 * kilometres**1.047)


def grs80_atmospheric_correction(height, kind="linear"):
    r"""Interpolate the GRS 80 atmospheric correction to add to measured gravity.

    Parameters
    ----------
    height : pint.Quantity
        Height above sea level as a scalar or array of lengths. The
        table spans 0 to 40 km. Outside it the chosen method extrapolates.
    kind : str or int, default "linear"
        Method or spline order supported by ``scipy.interpolate.interp1d``,
        for example ``"nearest"``, ``"quadratic"`` or ``3`` for a cubic spline.

    Returns
    -------
    pint.Quantity
        Additive correction in mGal with the shape of the input. Extrapolation
        can give negative values or NaN, depending on the method.

    Raises
    ------
    TypeError, ValueError
        If the input lacks shared length units or contains masked, non-real
        or non-finite heights.

    Notes
    -----
    GRS 80 includes the atmosphere in the mass of the Earth. The table
    gives the correction to measured gravity for moving the atmosphere
    inside the geoid [Moritz2000]_. Between neighbouring entries :math:`(h_i,c_i)`
    and :math:`(h_{i+1},c_{i+1})`, linear interpolation gives

    .. math::

        c(h) = c_i + (h-h_i)\frac{c_{i+1}-c_i}{h_{i+1}-h_i}.

    References
    ----------
    .. [Moritz2000] Moritz, H. (2000). Geodetic Reference System 1980.
       Journal of Geodesy, 74, 128–133, section 5.
       https://doi.org/10.1007/s001900050278

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.reductions import grs80_atmospheric_correction
    >>> c = grs80_atmospheric_correction([0, 250, 500] * u.m)
    >>> c.m_as(u.mGal).round(3).tolist()
    [0.87, 0.845, 0.82]
    """
    return _grs80_mgal(_height_in(height, u.m), kind) * u.mGal


def wenzel_atmospheric_correction(height):
    r"""Estimate the atmospheric correction to add to gravity with Wenzel's fit.

    Parameters
    ----------
    height : pint.Quantity
        Height above sea level as a scalar or array of lengths. PyGeoid
        evaluates the polynomial also for negative heights.

    Returns
    -------
    pint.Quantity
        Additive correction in mGal with the shape of the input.

    Raises
    ------
    TypeError, ValueError
        If the input lacks shared length units or contains masked, non-real
        or non-finite heights.

    Notes
    -----
    With :math:`h` in metres, the Wenzel (1985) approximation [Zahorec2021]_
    gives the correction in mGal as

    .. math::

        c(h) = 0.874 - 9.9\times10^{-5}h + 3.56\times10^{-9}h^2.

    The polynomial increases above its minimum near 14 km. Avoid using
    it to model the decay of the atmosphere at high altitudes.

    References
    ----------
    .. [Zahorec2021] Zahorec, P. et al. (2021). The first pan-Alpine surface-gravity
       database, a modern compilation that crosses frontiers. Earth System
       Science Data, 13, 2165–2209, equation (6).
       https://doi.org/10.5194/essd-13-2165-2021

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.reductions import wenzel_atmospheric_correction
    >>> c = wenzel_atmospheric_correction(1.5 * u.km)
    >>> round(float(c.m_as(u.mGal)), 5)
    0.73351
    """
    return _wenzel_mgal(_height_in(height, u.m)) * u.mGal


def pz90_atmospheric_correction(height):
    r"""Return the PZ-90 atmospheric term to add to a gravity anomaly.

    Parameters
    ----------
    height : pint.Quantity
        Height above sea level as a scalar or array of lengths. The real
        power law requires non-negative heights.

    Returns
    -------
    pint.Quantity
        Additive correction in mGal with the shape of the input. A negative
        height gives NaN.

    Raises
    ------
    TypeError, ValueError
        If the input lacks shared length units or contains masked, non-real
        or non-finite heights.

    Warns
    -----
    RuntimeWarning
        For a negative height under the default NumPy error settings.

    Notes
    -----
    PZ-90.11 accounts for the atmospheric mass above the station by
    reducing normal gravity by a term :math:`c` [PZ90]_. Subtracting this
    reduced normal gravity adds :math:`c` to the anomaly. PyGeoid uses
    the station height :math:`H` above sea level in kilometres, as in
    the non-negative branch of [Jiang2020]_. The correction in mGal is

    .. math::

        c(H) = 0.87\exp(-0.116 H^{1.047}).

    PyGeoid retains the invalid fractional power below sea level.
    The constant extension used in [Jiang2020]_ is a different prescription.

    References
    ----------
    .. [PZ90] Military Topographic Directorate (2014). Parameters of the
       Earth 1990 (PZ-90.11). Moscow, p. 22, equations (4.17)–(4.18).
       https://timofey.pro/static/pdfdocs/010_pz-90.pdf#page=22
    .. [Jiang2020] Jiang, T., Dang, Y. and Zhang, C. (2020). Gravimetric geoid
       modeling from the combination of satellite gravity model, terrestrial
       and airborne gravity data: a case study in the mountainous area,
       Colorado. Earth, Planets and Space, 72, equation (11).
       https://doi.org/10.1186/s40623-020-01287-y

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.reductions import pz90_atmospheric_correction
    >>> c = pz90_atmospheric_correction(1500 * u.m)
    >>> round(float(c.m_as(u.mGal)), 6)
    0.728615
    """
    return _pz90_mgal(_height_in(height, u.km)) * u.mGal
