"""Measured thin-layer relief corrections in the spherical approximation."""

from math import isqrt

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, magnitude_in

from pygeoid.models._height_comparison import _validate_convention


def _bouguer_modes(
    relief,
    *,
    convention,
    density,
    radius,
    evaluation_radius,
    gravitational_constant,
    functional,
    restore,
):
    r"""Return signed acceleration coefficients for a linear thin layer.

    Supply complete fully normalised real relief coefficients in an
    ObservationVector, in metres (signed radial relief approximated by
    orthometric height) or dimensionless height divided by ``radius``.
    The ordered identities per degree are C:n:0,...,C:n:n,S:n:1,...,S:n:n;
    no sine zonal exists. Missing values retain their explicit mask. The
    height convention declares the body-fixed frame, body, orthometric
    reference, tide and epoch (None for static), geocentric latitude and
    signed surface (no clamping of negative relief).

    Density contrast and the source and evaluation radii are scalar
    measured Quantities or exact quantities in physical units. Both
    radii are positive and the evaluation sphere is at or outside the
    source sphere. G is exact. No finite-thickness, interior or
    ellipsoidal terrain solution is inferred.

    For metre relief coefficient H, the exterior potential coefficient
    is :math:`4\pi G\rho H R^{n+2}/[(2n+1)r^{n+1}]`. Differentiating
    radially gives the positive-inward disturbance (factor n+1); the
    spherical anomaly subtracts twice the potential divided by r (factor
    n-1). Supported functional names are 'spherical-disturbance' and
    'spherical-anomaly'. This is not the ICGEM simple plate Bouguer
    correction, a classical anomaly or a full magnitude anomaly.

    Restore adds the topographic effect; remove subtracts it. All
    derivatives are first order at fixed coefficient axes, in the source
    basis of the measured inputs, including both radial derivatives.
    Degree zero has opposite signs in the two functionals; degree one
    anomaly is exactly zero, including its source response. The returned
    vector uses the original coefficient labels and mask in m/s².

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.referencing.heights import VerticalReference
    >>> from pygeoid.models._height_comparison import _HeightConvention
    >>> convention = _HeightConvention(Ellipsoid("sphere", "Earth", 2*u.m, 0),
    ...     VerticalReference("orthometric", "geoid", "zero-tide"),
    ...     "fixed", "geocentric", "signed")
    >>> relief = ObservationVector(("C:0:0",), Quantity.exact([1.]*u.m))
    >>> response = _bouguer_modes(relief, convention=convention,
    ...     density=2*u.kg/u.m**3, radius=2*u.m, evaluation_radius=4*u.m,
    ...     gravitational_constant=u.m**3/u.kg/u.s**2/(4*np.pi),
    ...     functional="spherical-anomaly", restore=True)
    >>> response.values.nominal.m_as(u.m/u.s**2).tolist()
    [-0.5]
    """
    _validate_convention(convention)
    if (
        convention.reference.kind != "orthometric"
        or convention.latitude_kind != "geocentric"
        or convention.surface != "signed"
    ):
        raise ValueError("Expected signed orthometric relief on geocentric axes")
    if functional not in ("spherical-disturbance", "spherical-anomaly"):
        raise ValueError("Only spherical harmonic terrain corrections are supported")
    if type(restore) is not bool or not isinstance(relief, ObservationVector):
        raise ValueError("Expected explicit sign and labelled measured coefficients")
    size = len(relief.ids)
    count = isqrt(size)
    if not count or count**2 != size:
        raise ValueError("Expected complete harmonic coefficient axes")
    degrees = np.repeat(np.arange(count), 2 * np.arange(count) + 1)
    labels = tuple(
        f"{kind}:{n}:{m}"
        for n in range(count)
        for kind, start in (("C", 0), ("S", 1))
        for m in range(start, n + 1)
    )
    if relief.ids != labels:
        raise ValueError("Unexpected harmonic coefficient order or support")
    den = _scalar(density, u.kg / u.m**3)
    R = _scalar(radius, u.m)
    r = _scalar(evaluation_radius, u.m)
    if R.nominal.magnitude <= 0 or r.nominal.magnitude < R.nominal.magnitude:
        raise ValueError("Expected positive exterior evaluation geometry")
    if isinstance(gravitational_constant, Quantity):
        raise TypeError("G must be an exact physical quantity")
    G = _scalar(gravitational_constant, u.m**3 / u.kg / u.s**2).nominal
    if G.magnitude <= 0:
        raise ValueError("Expected positive gravitational constant")

    h = relief.values
    if h.nominal.dimensionless:
        h = h.to(u.dimensionless) * R
    else:
        h = h.to(u.m)
    exponent = degrees + 2
    factor = degrees + (1 if functional == "spherical-disturbance" else -1)
    # Differentiate the degree-dependent power explicitly since exponent
    # varies by coefficient. Shared R/r modes cancel in their ratio.
    with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
        ratio = (R / r).to(u.dimensionless)
        q = float(ratio.nominal.magnitude)
        power = q**exponent
        delta = ratio - Quantity.exact(ratio.nominal)
        radial = Quantity.exact(power * u.dimensionless) + delta * (
            exponent * q ** (exponent - 1)
        )
        signed = (1 if restore else -1) * factor / (2 * degrees + 1)
        result = (h * den * radial * (4 * np.pi * G) * signed).to(u.m / u.s**2)
    return ObservationVector(relief.ids, result, relief.mask)


def _scalar(value, unit):
    measured = value if isinstance(value, Quantity) else Quantity.exact(value)
    raw = magnitude_in(measured.nominal, unit)
    array = np.asarray(raw)
    if (
        np.ma.isMaskedArray(raw)
        or array.dtype.kind not in "fiu"
        or array.shape != ()
        or not np.isfinite(array)
    ):
        raise ValueError("Expected finite measured scalar in physical units")
    return measured.to(unit)
