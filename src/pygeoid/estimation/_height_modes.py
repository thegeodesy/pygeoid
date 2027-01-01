"""Signed local uncertainty of an implicit telluroid root."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import Quantity, propagate

from pygeoid.models._height_anomaly import _locate_telluroid, _scalar_magnitude


class _HeightModes(NamedTuple):
    height_q: Quantity
    height_anomaly: Quantity
    residual: u.Quantity
    vertical_derivative: u.Quantity


def _height_modes(
    normal_potential,
    height_p,
    total_potential,
    *,
    vertical_derivative,
    minimum_gradient,
    bracket,
    height_tol,
    potential_tol,
):
    """Propagate signed responses through the implicit equation U(Q)=W(P).

    Parameters
    ----------
    normal_potential : callable
        Accepts a scalar exact ellipsoidal height (pint.Quantity) along
        the selected geodetic normal, returning a scalar measured
        Quantity in potential units. Its signed responses must be
        evaluated at fixed input height, not at a displaced root.
    height_p : Quantity
        Measured ellipsoidal height at P, in length units.
    total_potential : Quantity
        Measured total potential W(P), in potential units. Include
        observation-position effects explicitly, with the same sources
        as height_p where applicable.
    vertical_derivative : callable
        Accepts the nominal root height and returns a scalar pint.Quantity
        for the local derivative dU/dh in m/s² or equivalent; strictly
        negative (height increases upwards). It is the nominal
        derivative along the normal, not a separate random input.
    minimum_gradient : pint.Quantity
        Positive lower bound for abs(dU/dh) in acceleration units,
        selected by the caller to exclude poorly conditioned roots.
    bracket : pair of pint.Quantity
        Closed, ordered height bracket on decreasing normal potential.
    height_tol, potential_tol : pint.Quantity
        Positive tolerances for the existing nominal root solver.

    Returns
    -------
    _HeightModes
        Measured root height and height anomaly in metres, nominal
        potential residual in m²/s² and local derivative in m/s².
        Source identities and signed responses are retained. Exact
        cancellation of a shared datum also cancels unknown uncertainty
        in that source.

    Notes
    -----
    At the nominal root q, first-order differentiation gives

    dh_q = (dW - dU_fixed) / (dU/dh)(q),
    d(height anomaly) = dh_p - dh_q.

    The caller supplies mutually consistent body, ellipsoid, frame,
    epoch, tide and potential datum; the total potential includes the
    centrifugal term where appropriate. Plain input magnitudes do not
    imply known uncertainty: wrap them in Quantity.exact when exact,
    or explicitly declare their measured sources. No covariance,
    normal-field change or reference-height model is inferred. This
    local linearisation requires a differentiable, isolated root;
    the derivative threshold does not prove global admissibility of
    perturbed roots or adequacy of a first-order approximation.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> pot = u.m**2/u.s**2
    >>> def U(h):
    ...     return Quantity.exact((100-2*h.m_as(u.m))*pot)
    >>> result = _height_modes(
    ...     U, Quantity.exact(8*u.m), Quantity(90*pot, uncertainty=1),
    ...     vertical_derivative=lambda h: -2*u.m/u.s**2,
    ...     minimum_gradient=1*u.m/u.s**2, bracket=(0*u.m, 10*u.m),
    ...     height_tol=1e-10*u.m, potential_tol=1e-10*pot)
    >>> float(result.height_anomaly.nominal.m_as(u.m))
    3.0
    >>> float(result.height_anomaly.uncertainty.std.m_as(u.m))
    0.5
    """
    potential = u.m**2 / u.s**2
    acceleration = u.m / u.s**2

    def measured(value, unit):
        if not isinstance(value, Quantity):
            raise TypeError("Supply a labelled Quantity, exact or measured")
        converted = value.to(unit)
        _scalar_magnitude(converted.nominal, unit)
        return converted

    hp = measured(height_p, u.m)
    wp = measured(total_potential, potential)
    minimum = _scalar_magnitude(minimum_gradient, acceleration)
    if minimum <= 0:
        raise ValueError("Require a positive minimum vertical gradient")

    def normal(height):
        return measured(normal_potential(height), potential).nominal

    root = _locate_telluroid(
        normal,
        hp.nominal,
        wp.nominal,
        bracket=bracket,
        height_tol=height_tol,
        potential_tol=potential_tol,
    )
    normal_q = measured(normal_potential(root.height_q), potential)
    if normal_q.nominal - wp.nominal != root.residual:
        raise ValueError("Normal potential changed at the nominal root")
    derivative = _scalar_magnitude(vertical_derivative(root.height_q), acceleration)
    if derivative >= 0 or -derivative < minimum:
        raise ValueError("Non-decreasing or poorly conditioned telluroid root")
    inverse = 1.0 / derivative
    if not np.isfinite(inverse):
        raise ValueError("Unrepresentable inverse vertical derivative")

    # Each Jacobian is in output units per input unit; the inputs above
    # have already been converted to SI. The same source paths combine
    # with their signs before covariance, in the released foundation.
    height_q = propagate(root.height_q, (wp, [[inverse]]), (normal_q, [[-inverse]]))
    height_anomaly = hp - height_q
    return _HeightModes(
        height_q, height_anomaly, root.residual, derivative * acceleration
    )
