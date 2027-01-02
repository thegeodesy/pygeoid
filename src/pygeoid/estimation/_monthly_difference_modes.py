"""Joint signed responses of adjacent nominal monthly coefficient changes."""

from typing import NamedTuple

import numpy as np

from pygeoid.models._monthly_series import _month_index

from ._interval_covariance import _ordered
from ._temporal_responses import _identity, _joint_covariance, _numerical


class _MonthlyDifferenceModes(NamedTuple):
    months: tuple
    month_states: tuple[str, ...]
    pairs: tuple
    pair_states: tuple[str, ...]
    channels: tuple
    source_ids: tuple
    rows: tuple
    response: np.ndarray
    formal: np.ndarray | None
    calibrated: np.ndarray | None


def _monthly_difference_modes(
    rows, *, channels, source_ids, formal, calibrated, masked=()
):
    """Propagate selected signed responses through adjacent monthly changes.

    Parameters
    ----------
    rows : iterable
        Ordered (calendar month, responses) pairs. Month is a (year,
        month) tuple; responses is a real channel-by-source numerical
        matrix in a common basis, or None for an explicitly missing
        solution. Every intervening calendar label must be listed.
    channels, source_ids : iterable
        Unique ordered identities for the selected output channels and
        native uncertainty sources, respectively. A shared source uses
        the same column at every epoch.
    formal, calibrated : array-like or None
        Separate source covariance matrices in the declared column order.
        None denotes absent information; NaN denotes an unknown entry;
        zero means explicitly zero. For standardised independent response
        columns, explicitly supply an identity covariance.
    masked : iterable of tuple of int, optional
        Declared calendar labels of observed but excluded rows.

    Returns
    -------
    _MonthlyDifferenceModes
        Original months, states, all consecutive pairs and pair states,
        plus active difference rows labelled (earlier, later, channel).
        Response matrices are later-minus-earlier, channel order within
        each pair. Joint formal and calibrated covariance matrices apply
        to these same active rows; missing or masked pairs have no
        numerical response row. No gap is bridged.

    Notes
    -----
    Responses map each native uncertainty source to the selected output
    units (dimensionless for harmonic coefficients). Difference responses
    retain those units; covariance is in products of output units.
    Columns are subtracted before the existing joint covariance
    calculation, so common errors cancel, including unknown covariance
    of a source with exactly zero difference response. Shared intermediate
    errors can produce negative covariance between adjacent differences.
    No elapsed-time normalisation, physical reference conversion or
    inference of independence from calendar labels is made.

    Examples
    --------
    >>> result = _monthly_difference_modes(
    ...     [((2024, 1), [[1, 0, 0]]), ((2024, 2), [[0, 1, 0]]),
    ...      ((2024, 3), [[0, 0, 1]])],
    ...     channels=["C"], source_ids=["a", "b", "c"],
    ...     formal=np.eye(3), calibrated=None)
    >>> result.response.tolist()
    [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]]
    >>> result.formal.tolist()
    [[2.0, -1.0], [-1.0, 2.0]]
    """
    channels = tuple(map(_identity, _ordered(channels)))
    sources = tuple(map(_identity, _ordered(source_ids)))
    if (
        not channels
        or len(set(channels)) != len(channels)
        or not sources
        or len(set(sources)) != len(sources)
    ):
        raise ValueError("Expected unique channel and source identities")
    months, matrices = [], {}
    previous = None
    for month, raw in _ordered(rows):
        index = _month_index(month)
        if previous is not None and index != previous + 1:
            raise ValueError("Require consecutive explicit calendar labels")
        previous = index
        months.append(month)
        if raw is not None:
            a = _numerical(raw)
            if a.shape != (len(channels), len(sources)) or not np.isfinite(a).all():
                raise ValueError("Invalid monthly response matrix")
            matrices[month] = a
    excluded = set()
    for month in masked:
        _month_index(month)
        if month in excluded or month not in matrices:
            raise ValueError("Masked label must identify a unique supplied solution")
        excluded.add(month)
    states = tuple(
        "missing" if m not in matrices else "masked" if m in excluded else "available"
        for m in months
    )
    pairs = tuple(zip(months, months[1:]))
    pair_states, labels, responses = [], [], []
    for (earlier, later), a, b in zip(pairs, states, states[1:]):
        if "missing" in (a, b):
            pair_states.append("missing")
        elif "masked" in (a, b):
            pair_states.append("masked")
        else:
            pair_states.append("available")
            with np.errstate(over="ignore", invalid="ignore"):
                difference = matrices[later] - matrices[earlier]
            if not np.isfinite(difference).all():
                raise ValueError("Unrepresentable monthly response difference")
            labels.extend((earlier, later, channel) for channel in channels)
            responses.extend(difference)
    response = np.asarray(responses, dtype=float).reshape(-1, len(sources))
    return _MonthlyDifferenceModes(
        tuple(months),
        states,
        pairs,
        tuple(pair_states),
        channels,
        sources,
        tuple(labels),
        response,
        _joint_covariance(response, formal),
        _joint_covariance(response, calibrated),
    )
