"""Signed parameter contrasts of an epoch and its own temporal mean."""

from collections.abc import Mapping

import numpy as np

from ._interval_covariance import _ordered
from ._temporal_responses import _temporal_responses


def _epoch_mean_contrast(epoch, mean, *, source_ids, formal, calibrated):
    r"""Join selected epoch and interval-mean responses before differencing.

    Parameters
    ----------
    epoch, mean : mapping
        Existing labelled response rows from the epoch and interval
        assemblers. The keys identify the same selected coefficient
        channels. Each value is an ordered nonempty sequence of
        (parameter identity, signed numerical factor) pairs, not a
        nominal coefficient or marginal uncertainty. The mean may repeat
        an identity across validity segments and list its rows or terms
        in a different order from the epoch. Missing rows are not zero.
    source_ids : iterable
        Ordered distinct native parameter identities for the common
        covariance columns. The caller declares that equal identities
        refer to the same physical parameter in the same coefficient
        or coefficient-per-year basis and year convention. Distinct
        identities are not automatically assumed uncorrelated.
    formal, calibrated : array_like or None
        Independent declarations for the two native parameter covariance
        families, in `source_ids` order. None means absent information,
        NaN an unresolved entry, and zero an explicitly known covariance.

    Returns
    -------
    dict
        Common `support` and contrast `rows` in epoch row order, and
        `source_ids`. The `response` matrix contains epoch-minus-mean
        signed factors; `epoch_response` and `mean_response` retain the
        separate aligned operands. `formal` and `calibrated` contain
        contrast covariance (dimensionless squared coefficients).

    Notes
    -----
    First assemble each operand in a common parameter basis using the
    existing compensated row summation. Subtract these joined columns,
    then compute :math:`J C J^T` for the contrast rows. A shared parameter
    with identical assembled factors cancels exactly, even when a mean
    splits its response across several validity segments. No tolerance
    is used to erase small nonzero contrasts. Unknown covariance on a
    cancelled parameter does not affect the contrast, although it can
    still affect either constituent. No marginal covariance is formed,
    so unrepresentable or unknown marginal uncertainty does not obscure
    an otherwise representable contrast. No covariance is inferred from
    equal amplitudes, source names, overlapping times or marginal sigmas.
    This operation does not calculate or certify the nominal epoch or
    mean, their coverage, or their time-scale or reference conventions.

    Examples
    --------
    >>> epoch = {"C10": [("base", 1), ("drift", 2)]}
    >>> mean = {"C10": [("drift", 1.5), ("base", 1/3), ("base", 2/3)]}
    >>> result = _epoch_mean_contrast(
    ...     epoch, mean, source_ids=("base", "drift"),
    ...     formal=[[float("nan"), 0], [0, 4]], calibrated=None)
    >>> result["response"].tolist()
    [[0.0, 0.5]]
    >>> float(result["formal"][-1, -1])
    1.0
    """
    if (
        not isinstance(epoch, Mapping)
        or not isinstance(mean, Mapping)
        or not epoch
        or set(epoch) != set(mean)
    ):
        raise ValueError("Expected identical labelled epoch and mean support")
    sources = _ordered(source_ids)
    support = tuple(epoch)

    def assemble(operand):
        rows = {key: _ordered(operand[key]) for key in support}
        if any(not terms for terms in rows.values()):
            raise ValueError("Missing signed response row; declare explicit zeros")
        return _temporal_responses(
            rows, source_ids=sources, formal=None, calibrated=None
        )["response"]

    left, right = assemble(epoch), assemble(mean)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = left - right
    if not np.isfinite(delta).all():
        raise ValueError("Unrepresentable epoch-minus-mean response")
    rows = {
        key: tuple(zip(sources, factors, strict=True))
        for key, factors in zip(support, delta, strict=True)
    }
    result = _temporal_responses(
        rows, source_ids=sources, formal=formal, calibrated=calibrated
    )
    return result | dict(
        support=support,
        epoch_response=left,
        mean_response=right,
    )
