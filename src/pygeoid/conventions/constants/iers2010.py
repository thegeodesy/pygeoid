"""IERS Conventions (2010) numerical standards.

These constants follow working version 1.3.0 of the IERS Conventions (2010).
The TCG and TT values of Earth's gravitational parameter describe the
same estimate. Section 1.2 rounds the TT value after scaling. Its
uncertainty uses the full defining rate factor.

The November 2017 update to `Table 1.1
<https://iers-conventions.obspm.fr/conventions/content/chapter1/icc1.pdf#page=4>`_
gives the geoid potential ``W0`` as 62 636 853.4 m²/s². The uncertainty
of 0.02 m²/s² is the formal error of the estimate for epoch 2010.0
(`Sánchez et al. 2016 <https://doi.org/10.1007/s00190-016-0913-x>`_,
equation 23). The table retains the earlier scale factor ``R0``.
`IAG 2015 Resolution No. 1 <https://office.iag-aig.org/doc/5d7b8fd9d31dc.pdf>`_
fixes the same numerical potential as the IHRS reference level and
specifies the mean tide system for IHRS data and parameters.
``W0_IHRF`` remains an alias of ``W0`` for compatibility. Its uncertainty
describes the estimate only. The conventional reference is fixed.
"""

import numpy as _np
from astropy.constants import Constant as _Constant
from astropy.utils.masked import Masked as _Masked
from thegeodesy import u as _shared
from thegeodesy.conventions import iers2010 as _iers
from thegeodesy.earth import love_shida as _love_shida
from thegeodesy.metrology import Quantity as _Measurement
from thegeodesy.referencing.scaling import tcg_to_tt_gm as _tcg_to_tt_gm

from pygeoid.conventions import units as _u

from ._adapter import as_constant as _as_constant


class IERS2010(_Constant):
    default_reference = "IERS Conventions (2010)"
    _registry = {}
    _has_incompatible_units = set()


def _standard(symbol, name, *, abbrev=None, citation=None):
    """Keep PyGeoid's labels, including the common abbreviation for Earth GM."""
    definition = _iers.info(symbol)
    reference = None
    if citation is not None:
        reference = f"{definition.edition}, Table 1.1 ({citation})"

    return _as_constant(
        IERS2010,
        definition,
        abbrev=abbrev or symbol,
        name=name,
        reference=reference,
        missing=_np.nan,
    )


c = _standard("c", "Speed of light (SI defining constant)")
k = _standard("k", "Gaussian gravitational constant (scale-independent)")
L_G = _standard("L_G", "1 - d(TT)/d(TCG) (TT/TCG rate constant)")
L_B = _standard("L_B", "1 - d(TDB)/d(TCB) (TDB/TCB rate constant)")
TDB0 = _standard("TDB0", "TDB - TCB at JD 2443144.5 TAI (TDB/TCB offset)")
theta0 = _standard("theta0", "Earth Rotation Angle at J2000.0 (ERA/UT1)")
dtheta_dt = _standard("dtheta_dt", "Rate of advance of Earth Rotation Angle (UT1 day)")
G = _standard("G", "Constant of gravitation (SI/proper scale)")
GM_sun = _standard("GM_sun", "Heliocentric gravitational constant (TCB-compatible)")
J2_sun = _standard("J2_sun", "Dynamical form factor of the Sun (scale-independent)")
mu = _standard("mu", "Moon-Earth mass ratio (scale-independent)")
GM_earth_tcg = _standard(
    "GM_earth_tcg",
    "Geocentric gravitational constant (TCG-compatible)",
    abbrev="GM_earth",
    citation="Ries et al., 1992",
)
GM_earth_tt = _standard(
    "GM_earth_tt",
    "Geocentric gravitational constant (TT-compatible)",
    abbrev="GM_earth",
    citation="Ries et al., 1992",
)
a = _standard("a", "Equatorial radius of the Earth (TCG-compatible, zero tide)")
J2_earth = _standard(
    "J2_earth", "Dynamical form factor of the Earth (scale-independent, zero tide)"
)
rf = _standard(
    "rf", "Inverse flattening factor of the Earth (scale-independent, zero tide)"
)
ge = _standard(
    "ge", "Mean equatorial gravity (TCG-compatible, zero tide)", citation="Groten, 2004"
)
W0 = _standard(
    "W0", "Estimated potential of the geoid", citation="IAG 2015 Resolution No. 1"
)
W0_IHRF = W0
R0 = _standard("R0", "Tabulated geopotential scale factor (TCG-compatible)")
H = _standard("H", "Dynamical flattening (scale-independent)")
eps0 = _standard("eps0", "Obliquity of the ecliptic at J2000.0 (scale-independent)")
au = _standard("au", "Astronomical unit (TDB-compatible)")
L_C = _standard("L_C", "Average value of 1 - d(TCG)/d(TCB) (TCG/TCB rate constant)")
k2 = _standard("k2", "Nominal degree 2 Love number k2")
h2 = _standard("h2", "Nominal degree 2 Love number h2")
l2 = _standard("l2", "Nominal degree 2 Shida number l2")
DEGREE2_LOVE_NUMBERS = {"k": k2, "l": l2, "h": h2}
k20 = _standard("k20", "Nominal degree 2 Love number k20")

# Astropy looks up .si by the display name stored in a pickle. These
# labels from PyGeoid 0.0.6 serve only as keys for the current definitions.
for _old_name, _current in (
    (
        "Potential of the geoid (TCG-compatible, zero tide; same as the IHRF "
        "conventional W0 value from IAG 2015 Resolution No. 1)",
        W0,
    ),
    ("Geopotential scale factor GM_earth / W0 (TCG-compatible)", R0),
):
    IERS2010._registry[_old_name.lower()] = IERS2010._registry[_current.name.lower()]
del _old_name, _current

# Preserve exact magnitudes in the two catalogue units without converting
# kilometre-based values to SI and back.
_GM_UNITS = {
    _u.m**3 / _u.s**2: _shared.m**3 / _shared.s**2,
    _u.km**3 / _u.s**2: _shared.km**3 / _shared.s**2,
}


def tcg_to_tt(x):
    """Scale a TCG-compatible gravitational parameter to TT.

    Parameters
    ----------
    x : astropy.units.Quantity, pint.Quantity, thegeodesy.metrology.Quantity, array_like
        TCG-compatible gravitational parameter in m³/s² or equivalent units.
        Supply a positive finite scalar or vector for the shared GM
        conversion. Other legacy Astropy and Pint inputs and bare numbers
        retain elementwise scaling.

    Returns
    -------
    Quantity
        TT-compatible value in the input units. Measurements retain their
        uncertainty sources. Bare numbers give a dimensionless Astropy quantity.

    Raises
    ------
    ValueError
        If a thegeodesy measurement is invalid for GM scaling.

    Notes
    -----
    The factor is :math:`1-L_G` (IERS Conventions 2010, section 1.2,
    `Chapter 1 <https://iers-conventions.obspm.fr/conventions/content/chapter1/icc1.pdf#page=5>`_).
    Only quantities with this scaling law have that interpretation.
    Converting an epoch requires the elapsed time from the common reference
    epoch.

    Plain Astropy scalars and vectors in the catalogue units m³/s² and
    km³/s² use the shared conversion directly. Other Astropy units, masks
    and sample distributions use Astropy arithmetic with the same factor.

    Examples
    --------
    >>> from pygeoid.conventions.constants import iers2010
    >>> result = iers2010.tcg_to_tt(iers2010.GM_earth_tcg)
    >>> round(float(result.value))
    398600441522204
    """
    if isinstance(x, _Measurement):
        return _tcg_to_tt_gm(x)

    if isinstance(x, _shared.Quantity):
        try:
            return _tcg_to_tt_gm(x)
        except ValueError:
            # The legacy product also accepts other units and array shapes.
            return x * (1 - L_G)

    # Astropy subclasses such as distributions can store many samples
    # at each position. Leave their storage and arithmetic to Astropy.
    if (
        (type(x) is _u.Quantity or isinstance(x, _Constant))
        and x.unit in _GM_UNITS
        and x.ndim <= 1
        and x.size
        and x.dtype.kind in "iuf"
        and x.dtype.itemsize <= 8
        and _np.all(_np.isfinite(x.value) & (x.value > 0))
    ):
        gm = _shared.Quantity(x.value, _GM_UNITS[x.unit])
        return _u.Quantity(_tcg_to_tt_gm(gm).magnitude, x.unit)

    # Preserve Astropy masks, arbitrary shapes and other legacy inputs.
    return x * (1 - L_G)


def _latitude_number(lat, index):
    """Keep the original sine convention for bare radians and wrapped angles."""
    angle = lat.to_value(_u.rad) if isinstance(lat, _u.Quantity) else lat
    mask = getattr(angle, "mask", None)
    radians = _np.asarray(angle, dtype=float)
    valid = _np.isfinite(radians)
    if mask is not None:
        valid &= ~mask
    radians = _np.where(valid, radians, 0.0)
    # The latitude laws depend only on sin(phi), including when an angle
    # outside the principal latitude interval was supplied historically.
    if _np.any(abs(radians) > _np.pi / 2):
        radians = _np.arcsin(_np.sin(radians))
    number = _love_shida(radians * _shared.rad)[index]
    result = _np.where(valid, number, _np.nan) * _u.dimensionless_unscaled
    return result if mask is None else _Masked(result, mask=mask)


def l2_shida_number(lat: _u.deg = None) -> _u.dimensionless_unscaled:
    """Return the in-phase degree-two Shida number for horizontal displacement.

    Parameters
    ----------
    lat : ~astropy.units.Quantity or array_like, optional
        Geocentric latitude. Bare numbers are radians.

    Returns
    -------
    ~astropy.units.Quantity
        Dimensionless values with the shape of latitude, or the nominal
        constant if latitude is omitted.

    Notes
    -----
    The nominal value is 0.0847. For a supplied latitude use the
    latitude correction in IERS Conventions (2010), section 7.1.1,
    p. 105, via `thegeodesy.earth.love_shida`.

    Examples
    --------
    >>> from astropy import units as u
    >>> from pygeoid.conventions.constants.iers2010 import l2_shida_number
    >>> round(float(l2_shida_number(0 * u.deg)), 4)
    0.0846
    """
    if lat is None:
        return l2
    return _latitude_number(lat, 1)


def h2_love_number(lat: _u.deg = None) -> _u.dimensionless_unscaled:
    """Return the in-phase degree-two Love number for radial displacement.

    Parameters
    ----------
    lat : ~astropy.units.Quantity or array_like, optional
        Geocentric latitude. Bare numbers are radians.

    Returns
    -------
    ~astropy.units.Quantity
        Dimensionless values with the shape of latitude, or the nominal
        constant if latitude is omitted.

    Notes
    -----
    The nominal value is 0.6078. For a supplied latitude use the
    latitude correction in IERS Conventions (2010), section 7.1.1,
    p. 105, via `thegeodesy.earth.love_shida`.

    Examples
    --------
    >>> from astropy import units as u
    >>> from pygeoid.conventions.constants.iers2010 import h2_love_number
    >>> round(float(h2_love_number(0 * u.deg)), 4)
    0.6081
    """
    if lat is None:
        return h2
    return _latitude_number(lat, 0)
