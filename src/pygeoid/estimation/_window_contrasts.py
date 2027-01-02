"""Signed coefficient contrasts of two weighted monthly reference periods."""

from collections.abc import Mapping

import numpy as np

from pygeoid.models._monthly_mean import _monthly_mean

from ._interval_covariance import _ordered
from ._temporal_responses import _numerical, _temporal_responses


def _window_contrasts(
    rows, responses, indices, *, gap_policy, sources, formal, calibrated
):
    """Propagate two weighted references and their left-minus-right contrast.

    Parameters
    ----------
    rows : iterable
        (month ID, aligned complete GravityModel or None, left weight,
        right weight) in common month order. A zero weight excludes an
        observed month from that reference. None denotes a permanent gap;
        it never contributes to either reference.
    responses : mapping
        Exact month support, with real coefficient-by-source response
        matrices in common order, or None for a gap.
    indices : iterable of int
        Ordered distinct coefficient rows to select from each matrix.
    gap_policy : {'skip', 'reject'}
        Explicit gap treatment, as for the monthly mean.
    sources : iterable
        Ordered distinct native source identities.
    formal, calibrated : array_like or None
        Separate parameter covariance matrices in source order. None
        denotes absent information and NaN an unresolved covariance entry.

    Returns
    -------
    dict
        The two existing nominal references, ordered IDs, selected indices,
        and joint signed response and covariance arrays. Rows are labelled
        (left, index), then (right, index), then (contrast, index), in
        selection order. Cross-window covariance is in the off-diagonal
        blocks; contrast covariance is the final diagonal block.

    Notes
    -----
    Each window is independently normalised using the existing monthly
    mean. Project the signed difference of weights on centred responses,
    not the difference of marginal covariances or rounded reference
    responses. This cancels a common calibration exactly even with
    unequal normalised weights and unresolved covariance. Units remain
    those of the selected coefficient and native source basis.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> from pygeoid.models import GravityModel
    >>> model = GravityModel(
    ...     name="Synthetic", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([1], [0]))
    >>> rows = [("jan", model, 1, 0), ("feb", model, 1, 1)]
    >>> modes = {"jan": [[2, 9]], "feb": [[0, 9]]}
    >>> result = _window_contrasts(
    ...     rows, modes, [0], gap_policy="skip", sources=["local", "common"],
    ...     formal=[[4, 0], [0, 1]], calibrated=None)
    >>> result["response"].tolist()
    [[1.0, 9.0], [0.0, 9.0], [1.0, 0.0]]
    >>> float(result["formal"][-1, -1])
    4.0
    """
    rows = _ordered(rows)
    left = _monthly_mean(
        [(key, model, first) for key, model, first, _ in rows],
        gap_policy=gap_policy,
        include_outside=True,
    )
    right = _monthly_mean(
        [(key, model, second) for key, model, _, second in rows],
        gap_policy=gap_policy,
        include_outside=True,
    )
    live, w_left = left[:2]
    w_right = right[1]
    sources = _ordered(sources)
    indices = _ordered(indices)
    ids = tuple(key for key, _, _, _ in rows)
    if (
        not isinstance(responses, Mapping)
        or set(responses) != set(ids)
        or not indices
        or any(
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or i < 0
            for i in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Expected common month and distinct coefficient support")
    selected = []
    shape = None
    for key, model, _, _ in rows:
        raw = responses[key]
        if model is None:
            if raw is not None:
                raise ValueError("Responses supplied for permanent gap")
            continue
        if raw is None:
            raise ValueError("Missing observed month responses")
        array = _numerical(raw)
        if (
            array.ndim != 2
            or array.shape[1] != len(sources)
            or max(indices) >= array.shape[0]
            or (shape is not None and shape != array.shape)
            or not np.isfinite(array).all()
        ):
            raise ValueError("Invalid common coefficient response matrix")
        shape = array.shape
        selected.append(array[list(indices)])
    values = np.stack(selected)
    active = (w_left > 0) | (w_right > 0)
    values = values[active]
    a, b = w_left[active], w_right[active]
    # Centre over the union so both projections have the same origin.
    anchor = np.clip(0.0, values.min(axis=0), values.max(axis=0))
    with np.errstate(over="ignore", invalid="ignore"):
        centred = values - anchor
        weights = (a, b, a - b)
        output = {}
        for label, w in zip(("left", "right", "contrast"), weights, strict=True):
            for i, index in enumerate(indices):
                terms = []
                for j, source in enumerate(sources):
                    # Combine the anchor and all signed weighted deviations
                    # with the existing compensated response-row summation.
                    if label != "contrast":
                        terms.append((source, anchor[i, j]))
                    terms.extend((source, x) for x in w * centred[:, i, j])
                output[label, index] = terms
    result = _temporal_responses(
        output, source_ids=sources, formal=formal, calibrated=calibrated
    )
    return result | dict(ids=ids, live=live, indices=indices, left=left, right=right)
