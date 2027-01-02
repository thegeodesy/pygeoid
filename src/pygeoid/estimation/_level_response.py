"""Signed local response of a supplied simple level-equation root."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, propagate

from pygeoid.models._height_anomaly import _scalar_magnitude

from ._geoid_modes import _geoid_modes


class _LevelResponse(NamedTuple):
    height: ObservationVector
    potential: ObservationVector
    target: ObservationVector
    derivative: ObservationVector
    residual: ObservationVector
    inverse_derivative: ObservationVector
    direction: str


def _level_response(
    level,
    potential,
    target,
    derivative,
    *,
    direction,
    potential_tol,
    minimum_gradient,
):
    """Linearise a supplied simple root of model potential = target.

    Parameters
    ----------
    level : ObservationVector
        Exact nominal solved levels in length units, with evaluation IDs.
    potential, target : ObservationVector or Quantity
        Model potential at the fixed nominal levels and target potential,
        in m²/s² with signed measurement responses. The model must be
        labelled; a scalar measured target Quantity can be common to all
        levels. Labelled vectors can arrive in any order but must have
        exactly the same identity set as level.
    derivative : ObservationVector
        Signed nominal derivative of model potential along the declared
        level coordinate, in m/s². Either sign is permitted for this
        mathematical simple-root operation.
    direction : {'radial', 'normal'}
        Explicit outward radial or geodetic-normal level coordinate;
        this is caller evidence, not a computed projection.
    potential_tol, minimum_gradient : pint.Quantity
        Positive absolute residual tolerance and minimum absolute
        derivative, in potential and acceleration units, respectively.

    Returns
    -------
    _LevelResponse
        Measured levels, aligned model, target and derivative evidence,
        signed model-minus-target residual and signed inverse derivative
        in s²/m. The union of input masks applies to derived rows.

    Notes
    -----
    For F(h)=W_fixed(h)-target=0, the signed first-order root response
    is dh=(dtarget-dW_fixed)/D, where D=dW/dh. Multiplying each equation
    by a fixed sign to make its nominal derivative negative leaves the
    root and its response unchanged. This allows reuse of the existing
    decreasing-branch geoid response kernel, then restores the original
    signed residual and gain. Shared source modes cancel before
    covariance. Derivative uncertainty is retained as evidence but does
    not multiply first-order root motion. The caller establishes a
    differentiable isolated root and compatible body, frame, epoch,
    tide and potential datum; no root solving, physical branch choice,
    rotation or height conversion is performed.

    Examples
    --------
    >>> p = u.m**2/u.s**2
    >>> h = ObservationVector(("a",), Quantity.exact([5]*u.m))
    >>> w = ObservationVector(("a",), Quantity.exact([20]*p))
    >>> d = ObservationVector(("a",), Quantity.exact([2]*u.m/u.s**2))
    >>> result = _level_response(h, w, Quantity(20*p, uncertainty=1), d,
    ...     direction="normal", potential_tol=1e-10*p,
    ...     minimum_gradient=1*u.m/u.s**2)
    >>> result.height.values.uncertainty.std.m_as(u.m).tolist()
    [0.5]
    """
    if direction not in ("radial", "normal"):
        raise ValueError("Require explicit radial or normal direction")
    if not isinstance(level, ObservationVector):
        raise TypeError("Expected labelled nominal levels")
    ids = level.ids
    pot = u.m**2 / u.s**2
    acc = u.m / u.s**2

    def align(rows, unit):
        if not isinstance(rows, ObservationVector):
            raise TypeError("Expected labelled observations")
        if set(rows.ids) != set(ids):
            raise ValueError("Incompatible level identities")
        rows = rows.take(ids, require_all=True)
        return ObservationVector(ids, rows.values.to(unit), rows.mask)

    w = align(potential, pot)
    d = align(derivative, acc)
    if isinstance(target, Quantity):
        datum = target.to(pot)
        _scalar_magnitude(datum.nominal, pot)
        t = ObservationVector(ids, Quantity.stack(datum for _ in ids))
    else:
        t = align(target, pot)
    sign = np.where(d.values.nominal.m_as(acc) > 0, -1.0, 1.0)

    # The signs are fixed. Only the measured inputs supply response columns.
    selector = diags(sign)

    def signed(rows):
        values = propagate(rows.values.nominal * sign, (rows.values, selector))
        return ObservationVector(ids, values, rows.mask)

    checked = _geoid_modes(
        level,
        signed(w),
        signed(t),
        signed(d),
        potential_tol=potential_tol,
        minimum_gradient=minimum_gradient,
    )
    return _LevelResponse(
        checked.height,
        w,
        t,
        d,
        signed(checked.residual),
        signed(checked.inverse_derivative),
        direction,
    )
