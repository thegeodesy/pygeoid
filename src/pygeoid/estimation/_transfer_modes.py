"""Signed first-order responses of an uncertain Gaussian transfer."""

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._degree_filter import _degree_filter, _filtered_difference
from pygeoid.models._gaussian_smoothing import GaussianFilter
from pygeoid.models._model import GravityModel


class _TransferModes(NamedTuple):
    residual: GravityModel
    responses: Mapping[str, Harmonics]
    degrees: np.ndarray
    weights: np.ndarray
    weight_responses: Mapping[str, np.ndarray]


def _scalar_direction(direction, parameter):
    if not isinstance(direction, u.Quantity):
        raise TypeError("Expected an explicitly unit-bearing parameter response")
    if parameter.check("[length]"):
        compatible = direction.check("[length]")
    else:
        compatible = direction.units in (u.rad, u.deg, u.arcmin, u.arcsec)
    if not compatible:
        raise ValueError("Incompatible parameter response units")
    raw = direction.magnitude
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.ndim(raw)
        or not np.isfinite(raw)
    ):
        raise ValueError("Expected a finite scalar parameter response")
    value = np.longdouble(direction.m_as(parameter.units))
    if not np.isfinite(value):
        raise ValueError("Unrepresentable parameter response")
    return value


def _gaussian_transfer_response(gaussian, degrees, length_response, radius_response):
    """Return the dimensionless transfer response per signed source amplitude.

    The width response has angular or distance units according to the
    GaussianFilter declaration. The conversion-radius response has distance
    units for a metric width and must be None for an angular width.

    Examples
    --------
    >>> g = GaussianFilter(length=2*u.km, radius=2*u.km,
    ...                    definition="6sigma", identity="example")
    >>> _gaussian_transfer_response(g, [0, 6], 1*u.km, 1*u.km).tolist()
    [0.0, 0.0]
    """
    if not isinstance(gaussian, GaussianFilter):
        raise TypeError("Expected a GaussianFilter")
    # Validate degree indices by the existing operation.
    weights = gaussian.transfer(degrees)
    dl = _scalar_direction(length_response, gaussian.length)
    length = np.longdouble(gaussian.length.magnitude)
    if gaussian.radius is None:
        if radius_response is not None:
            raise ValueError("Angular width has no conversion radius")
        relative_radius = np.longdouble(0)
    else:
        dr = _scalar_direction(radius_response, gaussian.radius)
        relative_radius = dr / np.longdouble(gaussian.radius.magnitude)
    response = np.zeros_like(weights)
    # At zero width the first derivative vanishes, including at degree zero.
    if length == 0:
        return response

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        relative = dl / length - relative_radius
        if not np.isfinite(relative):
            raise ValueError("Unrepresentable relative parameter response")
        if relative == 0:
            return response
        x = np.longdouble(gaussian.sigma.m_as(u.rad)) * np.asarray(degrees)
        active = (x > 0) & np.isfinite(x)
        # Differentiate exp(-x²/2): dT = -x² T (dL/L - dR/R).
        # Evaluate the exponential in log form, before rounding to float,
        # to avoid inf*0 and premature loss in the saturated tail.
        z = x[active]
        log_abs = np.log(abs(relative)) + 2 * np.log(z) - z**2 / 2
        response[active] = -np.sign(relative) * np.exp(log_abs)
    if not np.isfinite(response).all():
        raise ValueError("Unrepresentable Gaussian transfer response")
    return response


def _response_difference(a, da, b, db):
    """Subtract two product-rule responses with compensated summation."""

    def two_sum(x, y):
        # Retain the low part of x + y when one term is much smaller.
        total = x + y
        part = total - x
        return total, (x - (total - part)) + (y - part)

    def component(name):
        with np.errstate(over="ignore", invalid="ignore"):
            left, lo_left = two_sum(getattr(a, name), getattr(da, name))
            right, lo_right = two_sum(getattr(b, name), getattr(db, name))
            value, remainder = two_sum(left, -right)
            result = value + (remainder + (lo_left - lo_right))
        if not np.isfinite(result).all():
            raise ValueError("Unrepresentable signed transfer response")
        return result

    return Harmonics(component("cosine"), component("sine"))


def _transfer_modes(
    left, right, *, gaussian, paired_modes, parameter_modes, complete, previous
):
    """Propagate one common uncertain Gaussian transfer before differencing.

    Parameters
    ----------
    left, right : GravityModel
        Aligned unfiltered fields on identical, explicitly complete
        coefficient support.
    gaussian : GaussianFilter
        One common nominal transfer. Its radius is the metric conversion
        radius, not a change to the fields' harmonic expansion basis.
    paired_modes : mapping of str to tuple of Harmonics
        Signed measured coefficient responses on the two input fields
        per dimensionless source amplitude. Use explicit zero harmonics
        for absent effects.
    parameter_modes : mapping of str to tuple of pint.Quantity
        Subset of the same source identities, with each pair giving
        (signed width response, signed conversion radius response).
        For angular width, the latter must be None. Sources not in this
        mapping have fixed transfer. Use explicit equal source IDs to
        propagate correlated coefficient, width and radius effects.
    complete : tuple of bool
        Explicit complete support declaration for each field.
    previous : tuple of tuple
        Explicit prior filter history for each field; both must be empty.

    Returns
    -------
    _TransferModes
        Filtered residual, signed combined coefficient modes, nominal
        degree transfer and signed degree transfer responses for the
        declared parameter sources. No source covariance is inferred.

    Notes
    -----
    For each field C the first-order response is T dC + dT C, using
    the original coefficients for the second term. Subtract the two
    combined signed responses only afterwards. This preserves cancellation
    of shared errors and leaves fixed-weight filtering unchanged. A
    conversion-radius change does not rescale or align model coefficients;
    any such measured coefficient effect must be explicitly supplied.
    Residual marginal errors are not inferred from the two models; the
    caller may propagate separate formal and calibrated source covariance
    assumptions using the returned signed modes.
    """
    if not isinstance(gaussian, GaussianFilter):
        raise TypeError("Expected a GaussianFilter")
    if (
        not isinstance(complete, tuple)
        or len(complete) != 2
        or any(flag is not True for flag in complete)
        or not isinstance(previous, tuple)
        or previous != ((), ())
        or not isinstance(paired_modes, Mapping)
        or not isinstance(parameter_modes, Mapping)
        or not set(parameter_modes) <= set(paired_modes)
        or any(
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(pair, (tuple, list))
            or len(pair) != 2
            for key, pair in paired_modes.items()
        )
    ):
        raise ValueError("Invalid paired support, history or source declaration")
    a = gaussian.apply(
        left,
        complete=True,
        modes={k: v[0] for k, v in paired_modes.items()},
        previous=previous[0],
    )
    b = gaussian.apply(
        right,
        complete=True,
        modes={k: v[1] for k, v in paired_modes.items()},
        previous=previous[1],
    )
    if not np.array_equal(a.degrees, b.degrees):
        raise ValueError("Expected identical retained degree support")
    variations = {}
    residual, responses = _filtered_difference(
        a.filtered,
        b.filtered,
        filters=(),
        mode="residual",
        paired_modes={
            key: (a.modes[key], b.modes[key])
            for key in paired_modes
            if key not in parameter_modes
        },
        complete=complete,
    )
    for key in parameter_modes:
        pair = parameter_modes[key]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected signed width and radius response pair")
        # Per-field derivatives, before subtraction, reuse the existing
        # degree-filter operation and its validation of retained support.
        dt = _gaussian_transfer_response(gaussian, a.degrees, *pair)
        dt.setflags(write=False)
        variations[key] = dt
        effects = []
        for field in (a, b):
            contribution = _degree_filter(
                replace(field.original, errors={}),
                field.degrees,
                dt,
                complete=True,
            ).coefficients
            effects.append(contribution)
        responses[key] = _response_difference(
            a.modes[key], effects[0], b.modes[key], effects[1]
        )

    return _TransferModes(
        residual,
        MappingProxyType({key: responses[key] for key in paired_modes}),
        a.degrees,
        a.weights,
        MappingProxyType(variations),
    )
