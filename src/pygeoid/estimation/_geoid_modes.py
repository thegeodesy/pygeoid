"""Signed first-order height changes at supplied equipotential roots."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, propagate

from pygeoid.models._height_anomaly import _scalar_magnitude


class _GeoidModes(NamedTuple):
    height: ObservationVector
    potential: ObservationVector
    datum: ObservationVector
    radial_derivative: ObservationVector
    residual: ObservationVector
    inverse_derivative: ObservationVector


def _geoid_modes(
    level, potential, datum, radial_derivative, *, potential_tol, minimum_gradient
):
    """Propagate labelled perturbations of W(r)=W0 at supplied geoid roots.

    Parameters
    ----------
    level : ObservationVector
        Nominal solved heights in metres, with unique evaluation IDs.
        These are the heights on fixed outward radial lines relative
        to the caller's declared radial references, not geodetic-normal
        heights. Their own uncertainty must not have been propagated.
    potential : ObservationVector
        Total potential W at the fixed nominal levels in m²/s²,
        including any centrifugal term. Supply signed source responses
        for the fixed levels, e.g. from gravity coefficients, rotation
        and position effects other than movement of the unknown roots.
    datum : Quantity or ObservationVector
        Target potential W0 in m²/s², with signed responses. A scalar
        Quantity specifies one common datum for all evaluation IDs.
        A vector must carry an explicit matching set of IDs.
    radial_derivative : ObservationVector
        Signed potential derivative dW/dr at each nominal root in m/s².
        Use the outward radial direction; the physical branch decreases
        outwards. Retain supplied derivative responses as evidence,
        but only the nominal derivative enters first-order root motion.
    potential_tol : pint.Quantity
        Positive upper bound on the absolute nominal equation residual,
        in potential units.
    minimum_gradient : pint.Quantity
        Positive lower bound for abs(dW/dr), in acceleration units,
        chosen to exclude singular or poorly conditioned roots.

    Returns
    -------
    _GeoidModes
        Labelled measured heights, supplied potential, datum and
        derivative, fixed-level residual W-W0, and inverse derivative
        (s²/m). Original level ID order is retained; differences have
        the union of input masks. Masked gains and residuals use zero
        placeholders, not observations.

    Notes
    -----
    At a differentiable nominal root, D=dW/dr,

    dr = (dW0 - dW_fixed) / D.

    A derivative perturbation multiplies root movement, which is itself
    first order, so no separate derivative-source path enters this
    linearisation. Its effects on W_fixed, if any, must already be
    included in potential. Shared modes in W and W0 cancel before
    covariance. No derivative magnitude, unknown covariance, datum
    transform or height correction inferred. The caller supplies
    the actual solved level and compatible body, frame, tide convention,
    epoch, rotation and potential datum. The residual and derivative
    checks do not establish that a perturbed level exists on the same
    physical branch or that a finite uncertainty is adequately linear.

    Examples
    --------
    >>> p = u.m**2/u.s**2
    >>> h = ObservationVector(("site",), Quantity.exact([1]*u.m))
    >>> w = ObservationVector(("site",), Quantity([30]*p, uncertainty=0.3))
    >>> d = ObservationVector(("site",), Quantity.exact([-3]*u.m/u.s**2))
    >>> r = _geoid_modes(h, w, Quantity.exact(30*p), d,
    ...                  potential_tol=1e-10*p, minimum_gradient=1*u.m/u.s**2)
    >>> r.height.values.uncertainty.std.m_as(u.m).round(12).tolist()
    [0.1]
    """
    if not isinstance(level, ObservationVector):
        raise TypeError("Supply labelled nominal levels")
    ids = level.ids
    length = u.m
    pot = u.m**2 / u.s**2
    acceleration = u.m / u.s**2
    tolerance = _scalar_magnitude(potential_tol, pot)
    minimum = _scalar_magnitude(minimum_gradient, acceleration)
    if tolerance <= 0 or minimum <= 0:
        raise ValueError("Expected positive residual tolerance and gradient bound")

    def aligned(value, unit):
        if not isinstance(value, ObservationVector):
            raise TypeError("Supply labelled observations")
        if set(value.ids) != set(ids):
            raise ValueError("Incompatible geoid level identities")
        rows = value.take(ids, require_all=True)
        quantity = rows.values.to(unit)
        raw = quantity.nominal.magnitude
        if (
            np.ma.is_masked(raw)
            or np.asarray(raw).dtype.kind not in "fiu"
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected finite real nominal values")
        return ObservationVector(ids, quantity, rows.mask)

    nominal = aligned(level, length)
    if any(matrix.nnz for matrix in nominal.values.responses.values()):
        raise ValueError("Expected nominal levels without propagated uncertainty")
    w = aligned(potential, pot)
    derivative = aligned(radial_derivative, acceleration)
    if isinstance(datum, Quantity):
        target = datum.to(pot)
        _scalar_magnitude(target.nominal, pot)
        w0 = ObservationVector(ids, Quantity.stack(target for _ in ids))
    else:
        w0 = aligned(datum, pot)

    missing = np.logical_or.reduce([nominal.mask, w.mask, w0.mask, derivative.mask])
    active = ~missing
    d = derivative.values.nominal.m_as(acceleration)
    if np.any(d[active] > -minimum):
        raise ValueError("Singular, non-decreasing or poorly conditioned geoid root")

    difference = np.zeros(len(ids))
    gain = np.zeros(len(ids))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        difference[active] = (
            w.values.nominal.m_as(pot)[active] - w0.values.nominal.m_as(pot)[active]
        )
        if np.any(np.abs(difference[active]) > tolerance):
            raise ValueError("Nominal geoid potential residual exceeds tolerance")
        np.divide(1.0, d, out=gain, where=active)
    if not np.isfinite(gain).all():
        raise ValueError("Unrepresentable inverse radial derivative")

    # Already converted into SI; sparse diagonal paths retain the
    # signed shared sources and avoid dense row-by-row covariance.
    heights = propagate(
        nominal.values.nominal, (w0.values, diags(gain)), (w.values, diags(-gain))
    )
    selector = diags(active.astype(float))
    residual = propagate(difference * pot, (w.values, selector), (w0.values, -selector))
    return _GeoidModes(
        ObservationVector(ids, heights, missing),
        w,
        w0,
        derivative,
        ObservationVector(ids, residual, missing),
        ObservationVector(ids, Quantity.exact(gain * u.s**2 / u.m), missing),
    )
