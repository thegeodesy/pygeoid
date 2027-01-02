"""Independent resubstitution of labelled level-surface candidates."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.referencing.heights import VerticalReference

from ._gravity import _ids
from ._height_anomaly import _scalar_magnitude
from ._level_iteration import _GRAD, _POT, _column
from ._model import _label


class _LevelClosure(NamedTuple):
    ids: tuple[str, ...]
    candidate: u.Quantity
    potential: u.Quantity
    gradient: u.Quantity
    residual: u.Quantity
    height_residual: u.Quantity
    height_correction: u.Quantity
    mask: np.ndarray
    reference: VerticalReference
    datum: u.Quantity
    datum_id: str


def _level_closure(
    ids,
    candidate,
    evaluator,
    *,
    missing,
    datum,
    datum_id,
    evaluation_datum,
    candidate_reference,
    evaluation_reference,
):
    """Resubstitute a candidate height with an independently bound evaluator.

    Parameters
    ----------
    ids : sequence of str
        Ordered, distinct evaluation identities.
    candidate : pint.Quantity
        Per-site ellipsoidal height, outward positive, in length units.
    evaluator : callable
        Independent evaluator accepting (IDs, heights in metres). Return
        (same IDs, total potential, signed outward height derivative,
        Boolean missing vector), on the same geodetic normals. The caller
        binds identical horizontal sites, body, frame, epoch and tide.
    missing : array-like of bool
        Explicit unavailable candidates. These are not evaluated.
    datum : pint.Quantity
        Scalar target total potential W0, in potential units.
    datum_id, evaluation_datum : str
        Independently declared matching potential datum identities.
    candidate_reference, evaluation_reference : VerticalReference
        Matching, explicitly declared ellipsoidal height references.

    Returns
    -------
    _LevelClosure
        Candidate and evaluated SI quantities, signed potential residual
        W(h)-W0, first-order equivalent height residual (W(h)-W0)/dW/dh
        (candidate minus root) and opposite outward correction, in metres.
        Missing samples have NaN evaluated values and residuals.

    Notes
    -----
    The signed derivative must be finite and strictly negative; a positive
    downward gravity magnitude is not this derivative. Unmasked unusable
    gradients or unrepresentable residuals are errors, not zero closure.
    This is a local linear equivalent height, not another root solver or
    a guarantee of convergence. No datum or time-scale conversion occurs.

    Examples
    --------
    >>> ref = VerticalReference("ellipsoidal", "F surface", "zero-tide")
    >>> def evaluate(keys, h):
    ...     return keys, (10-h.m_as(u.m))*_POT, [-1]*_GRAD, [False]
    >>> out = _level_closure(("a",), [4]*u.m, evaluate, missing=[False],
    ...     datum=5*_POT, datum_id="D", evaluation_datum="D",
    ...     candidate_reference=ref, evaluation_reference=ref)
    >>> out.residual.magnitude.tolist(), out.height_correction.magnitude.tolist()
    ([1.0], [1.0])
    """
    ids = _ids(ids)
    _label(datum_id)
    _label(evaluation_datum)
    if (
        datum_id != evaluation_datum
        or not isinstance(candidate_reference, VerticalReference)
        or not isinstance(evaluation_reference, VerticalReference)
        or candidate_reference.kind != "ellipsoidal"
        or candidate_reference.tide is None
        or candidate_reference != evaluation_reference
    ):
        raise ValueError("Incompatible level potential or height datum")
    if not callable(evaluator):
        raise TypeError("Expected an independent evaluator")
    target = _scalar_magnitude(datum, _POT)
    heights = _column(candidate, u.m, len(ids))
    mask = np.asarray(missing)
    if (
        np.ma.isMaskedArray(missing)
        or mask.dtype != bool
        or mask.shape != (len(ids),)
        or not np.isfinite(heights[~mask]).all()
    ):
        raise ValueError("Expected explicit finite candidate support")
    mask = mask.copy()
    potential, gradient, residual, height_residual = (
        np.full(len(ids), np.nan) for _ in range(4)
    )
    index = np.flatnonzero(~mask)
    if index.size:
        labels = tuple(ids[i] for i in index)
        keys, w, g, absent = evaluator(labels, heights[index].copy() * u.m)
        if (
            _ids(keys) != labels
            or np.ma.isMaskedArray(absent)
            or np.asarray(absent).dtype != bool
            or np.shape(absent) != (len(index),)
        ):
            raise ValueError("Mismatched evaluator sample support")
        w, g = _column(w, _POT, len(index)), _column(g, _GRAD, len(index))
        absent = np.asarray(absent)
        mask[index[absent]] = True
        index = index[~absent]
        w, g = w[~absent], g[~absent]
        if not np.isfinite(w).all() or not np.isfinite(g).all() or np.any(g >= 0):
            raise ValueError("Unusable potential or signed height gradient")
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            r = w - target
            dh = r / g
        if (
            not np.isfinite(r).all()
            or not np.isfinite(dh).all()
            or np.any((r != 0) & (dh == 0))
        ):
            raise ValueError("Unrepresentable level closure or height residual")
        potential[index], gradient[index], residual[index], height_residual[index] = (
            w,
            g,
            r,
            dh,
        )
    return _LevelClosure(
        ids,
        heights * u.m,
        potential * _POT,
        gradient * _GRAD,
        residual * _POT,
        height_residual * u.m,
        -height_residual * u.m,
        mask,
        candidate_reference,
        target * _POT,
        datum_id,
    )
