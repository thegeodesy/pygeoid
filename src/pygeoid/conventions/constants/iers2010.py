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
from thegeodesy.conventions import iers2010 as _iers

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


def tcg_to_tt(x):
    """Scale a TCG-compatible quantity by the defining rate 1 − L_G.

    Use this relation for quantities such as the geocentric gravitational
    parameter (IERS Conventions 2010, section 1.2). Converting an epoch
    requires the elapsed time from the common reference epoch.
    """
    return x * (1 - L_G)


def l2_shida_number(lat: _u.deg = None) -> _u.dimensionless_unscaled:
    """Return degree 2 Shida number (l2,0).

    If `lat` is None, the nominal degree 2 Shida number l2=0.0847
    will be returned.

    Parameters
    ----------
    lat : ~pygeoid.conventions.units.Quantity, optional
        Geocentric (spherical) latitude. If given, a small latitude
        dependence will be considered.

    Returns
    -------
    l2 : ~pygeoid.conventions.units.Quantity
        Nominal degree 2 Shida number.

    Notes
    -----

    References
    ----------
    - IERS Conventions (2010), section 7.1.1, page 105.

    """
    if lat is not None:
        return l2 + 0.0002 * (3 * _np.sin(lat) ** 2 - 1) / 2
    else:
        return l2


def h2_love_number(lat: _u.deg = None) -> _u.dimensionless_unscaled:
    """Return degree 2 Love number (h2,0).

    If `lat` is None, the nominal degree 2 Love number h2=0.6078
    will be returned.

    Parameters
    ----------
    lat : ~pygeoid.conventions.units.Quantity, optional
        Geocentric (spherical) latitude. If given, a small latitude
        dependence will be considered.

    Returns
    -------
    h2 : ~pygeoid.conventions.units.Quantity
        Nominal degree 2 Love number.

    References
    ----------
    - IERS Conventions (2010), section 7.1.1, page 105.

    """
    if lat is not None:
        return h2 - 0.0006 * (3 * _np.sin(lat) ** 2 - 1) / 2
    else:
        return h2
