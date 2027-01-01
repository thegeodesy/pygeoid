"""Signed first-order height contributions to labelled point anomalies."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, magnitude_in


class _AnomalyModes(NamedTuple):
    ids: tuple[str, ...]
    full: ObservationVector | None
    spherical: ObservationVector | None


def _factor(pair, ids, unit):
    labels, value = pair
    if (
        isinstance(labels, (str, bytes, Set, Mapping))
        or np.ma.is_masked(labels)
        or tuple(labels) != ids
    ):
        raise ValueError("Expected ordered site labels for the linearisation")
    raw = magnitude_in(value, unit)
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.shape(raw) != (len(ids),)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Expected finite real paired linearisation values")
    # Retain the declared units for the signed addition. Going through
    # an intermediate SI representation can round a native-unit factor
    # and leave a spurious unresolved source after cancellation.
    native = np.asarray(value.magnitude, dtype=float)
    if (
        not np.isfinite(native).all()
        or not np.isfinite(np.asarray(raw, dtype=float)).all()
    ):
        raise ValueError("Unrepresentable linearisation")
    return native * value.units


def _perturbation(vector, ids, unit):
    if not isinstance(vector, ObservationVector) or vector.ids != ids:
        raise ValueError("Expected matched response vectors")
    # Validate the physical dimension without changing the native response
    # basis. The nominal values are not terms in the first-order anomaly.
    value = vector.values.to(vector.values.original_unit)
    magnitude_in(value.nominal, unit)
    return Quantity.from_responses(
        np.zeros(len(ids)) * value.original_unit, value.responses
    )


def _anomaly_modes(
    full_gravity, spherical_gravity, height, *, normal_gradient, normal_gravity, radius
):
    """Return paired signed first-order gravity anomaly perturbations.

    Parameters
    ----------
    full_gravity, spherical_gravity : ObservationVector
        Gravity anomaly response contributions at fixed height anomaly,
        in acceleration units. The full contribution includes the actual
        gravity and all normal-field changes at fixed comparison height;
        the spherical contribution includes the inward disturbing
        derivative, and changes of gamma/r at fixed height anomaly.
    height : ObservationVector or None
        Responses of the positive-up height anomaly zeta = h(P) - h(Q),
        in length units, with the same ordered IDs. None denotes absent
        height information, not an exact zero height response.
    normal_gradient, normal_gravity, radius : tuple
        Ordered site IDs and exact local values of the normal vertical
        derivative at Q, normal gravity at P and geocentric radius at P,
        in acceleration/length, acceleration and length units.

    Returns
    -------
    _AnomalyModes
        Site IDs and zero-nominal, response-bearing ObservationVectors
        in m/s². An absent height gives None for both anomalies. Otherwise
        each output mask is the union of its gravity and height masks.

    Notes
    -----
    For the full magnitude anomaly g(P)-gamma(Q), changing zeta moves Q
    down by the same amount at fixed h(P). Its height response is thus
    gamma_h(Q) dzeta. The spherical definition -T_r-2T/r with T=gamma*zeta
    contributes -2 gamma(P)/r(P) dzeta. The caller supplies the local
    linearisation and all other responses at fixed zeta, including any
    changes in h(P), gravity magnitude, gamma, or radius. No geocentric
    radius is substituted for geodetic height, and neither nominal anomaly
    nor nonlinear telluroid is recomputed.

    The same metrology Source in paired inputs denotes the same signed
    direction; unknown covariance is preserved unless its response cancels.
    Nominal values in the measurement vectors are deliberately not added.
    Masked rows remain excluded even when their placeholder responses
    happen to cancel.

    Examples
    --------
    >>> from thegeodesy.metrology import Quantity, Source
    >>> s = Source("shared", True)
    >>> unit = u.m / u.s**2
    >>> ids = ("A",)
    >>> g = ObservationVector(ids, Quantity.from_responses([0]*unit, {s: [[1]]}))
    >>> z = ObservationVector(ids, Quantity.from_responses([0]*u.m, {s: [[2]]}))
    >>> result = _anomaly_modes(g, g, z, normal_gradient=(ids, [-0.5]/u.s**2),
    ...     normal_gravity=(ids, [8]*unit), radius=(ids, [32]*u.m))
    >>> result.full.values.uncertainty.missing
    ()
    >>> result.full.values.covariance(result.spherical.values).m_as(unit**2).tolist()
    [[0.0]]
    """
    if not isinstance(full_gravity, ObservationVector):
        raise TypeError("Expected a full gravity response vector")
    ids = full_gravity.ids
    unit = u.m / u.s**2
    f = _perturbation(full_gravity, ids, unit)
    s = _perturbation(spherical_gravity, ids, unit)
    gradient = _factor(normal_gradient, ids, u.s**-2)
    gamma = _factor(normal_gravity, ids, unit).m_as(unit)
    r = _factor(radius, ids, u.m).m_as(u.m)
    if np.any(gamma <= 0) or np.any(r <= 0):
        raise ValueError("Expected positive normal gravity and geocentric radius")
    with np.errstate(over="raise", invalid="raise"):
        spherical_gradient = -2 * (gamma / r)
    if not np.isfinite(spherical_gradient).all():
        raise ValueError("Unrepresentable spherical height factor")
    if height is None:
        return _AnomalyModes(ids, None, None)
    z = _perturbation(height, ids, u.m)

    def combine(vector, g, factor):
        # Compute the derivative in the original gravity and height units
        # before adding, so a shared signed response cancels in its native
        # basis whenever the caller's values represent that cancellation.
        derivative = factor.to(g.original_unit / z.original_unit)
        values = (g + z * derivative).to(unit)
        mask = tuple(a or b for a, b in zip(vector.mask, height.mask, strict=True))
        return ObservationVector(ids, values, mask)

    return _AnomalyModes(
        ids,
        combine(full_gravity, f, gradient),
        combine(spherical_gravity, s, spherical_gradient / u.s**2),
    )
