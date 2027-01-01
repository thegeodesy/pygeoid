"""Joint signed covariance of exact means on common packed coefficient support."""

from collections.abc import Mapping, Set

import numpy as np
from thegeodesy.numerics import harmonic_size

from pygeoid.models._interval_coefficients import _interval_coefficients

from ._temporal_responses import _identity, _temporal_responses


def _ordered(values):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError("Expected an ordered declaration")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("Expected an ordered declaration") from exc


def _interval_covariance(
    degree, entries, *, intervals, support, convention, source_ids, formal, calibrated
):
    """Propagate exact interval means through a shared parameter covariance.

    Parameters
    ----------
    degree : int
        Maximum degree of the complete, common packed coefficient input.
    entries : iterable
        As for the existing interval assembler: each packed coefficient is
        a pair of C/S term sequences (source identity, segment). A segment
        holds start, end, kind, amplitude, origin and period in numerical
        years. Reuse this same declaration for every interval; in particular
        a clipped validity boundary does not reset any term's origin.
    intervals : mapping of str to pair of float
        Two or more labelled positive-width intervals, in desired order.
        Overlap is permitted. Each must have full declared time coverage.
    support : iterable of (int, {'C', 'S'})
        Ordered distinct packed-index/channel pairs, the same for all means.
        Indices are zero-based, degree-major, with no inferred missing terms.
    convention : str
        Explicit caller-resolved numerical year convention. No calendar
        conversion or inference takes place here.
    source_ids : iterable
        Ordered distinct native parameter identities, including inactive
        terms on the selected support. The caller declares shared IDs and
        their native units. A rate cannot share an amplitude column.
        Equal numeric amplitudes do not imply sharing.
    formal, calibrated : array_like or None
        Separate explicit native parameter covariance matrices in the
        source_ids order. None is absent information, NaN a missing entry,
        zero explicitly known covariance. No independence assumed.

    Returns
    -------
    dict
        Common support, ordered labelled intervals, convention and degree.
        Rows use (interval label, packed index, channel) order, interval
        major. Means (one row per interval, one column per support item)
        contain nominal dimensionless coefficients. The signed response
        matrix is row-by-source, with repeated IDs combined before covariance.
        Formal/calibrated joint covariance (coefficient squared) preserves
        separate missingness. Terms retain original and clipped validity
        windows, origins, periods and factors for every selected row.

    Notes
    -----
    The interval assembler analytically integrates the supplied basis on
    covered segments, rather than averaging snapshots. The existing joint
    response helper computes J C J.T, including signed shared parameters and
    cancellation of repeated factors before checking unknown covariance.
    Covariance in native trend units (coefficient/year) must be consistent
    with the caller's year convention. Coefficient uncertainty is not
    inferred from marginal sigmas, time overlap or a common model name.

    Examples
    --------
    >>> c = [("trend", (0, 3, "linear", 2, 0, None))]
    >>> s = [("zero", (0, 3, "constant", 0, 0, None))]
    >>> result = _interval_covariance(
    ...     0, [(c, s)], intervals={"a": (0, 1), "b": (1, 2)},
    ...     support=[(0, "C")], convention="numerical years",
    ...     source_ids=["trend"], formal=[[4]], calibrated=None)
    >>> result["means"].ravel().tolist()
    [1.0, 3.0]
    >>> result["formal"].tolist()
    [[1.0, 3.0], [3.0, 9.0]]
    """
    if (
        type(degree) is not int
        or not 0 <= degree <= 2190
        or not isinstance(convention, str)
        or not convention.strip()
        or not isinstance(intervals, Mapping)
        or len(intervals) < 2
        or any(not isinstance(k, str) or not k.strip() for k in intervals)
    ):
        raise ValueError("Expected labelled intervals and explicit year convention")
    support = tuple(_ordered(item) for item in _ordered(support))
    if not support or any(
        len(row) != 2
        or isinstance(row[0], (bool, np.bool_))
        or not isinstance(row[0], (int, np.integer))
        or not 0 <= row[0] < harmonic_size(degree)
        or not isinstance(row[1], str)
        or row[1] not in ("C", "S")
        for row in support
    ):
        raise ValueError("Invalid selected packed coefficient support")
    support = tuple((int(index), channel) for index, channel in support)
    if len(set(support)) != len(support):
        raise ValueError("Repeated selected coefficient support")
    source_ids = _ordered(source_ids)
    # Materialise the nested declarations once, so one-shot iterables cannot
    # silently produce different support or terms on a later interval.
    entries = tuple(
        tuple(
            tuple(
                (identity, _ordered(segment)) for identity, segment in _ordered(terms)
            )
            for terms in _ordered(pair)
        )
        for pair in _ordered(entries)
    )
    # A shared column can perturb several amplitudes, but a rate has
    # different native units from a constant or seasonal amplitude.
    rates = {}
    for index, channel in support:
        if index >= len(entries) or len(entries[index]) != 2:
            raise ValueError("Invalid packed support")
        for identity, segment in entries[index][int(channel == "S")]:
            if len(segment) != 6:
                raise ValueError("Invalid temporal segment")
            rate = segment[2] == "linear"
            if rates.setdefault(_identity(identity), rate) != rate:
                raise ValueError("Incompatible native units for a shared source")

    rows, terms = {}, {}
    means, bounds = [], []
    for key, interval in intervals.items():
        start, end = _ordered(interval)
        assembly = _interval_coefficients(
            degree, entries, start=start, end=end, retain_metadata=True
        )
        bounds.append((key, assembly.interval))
        nominal = []
        for index, channel in support:
            i = int(channel == "S")
            row = (key, index, channel)
            field = assembly.harmonics.sine if i else assembly.harmonics.cosine
            nominal.append(field[index])
            rows[row] = assembly.responses[index][i]
            terms[row] = assembly.terms[index][i]
        means.append(nominal)
    result = _temporal_responses(
        rows, source_ids=source_ids, formal=formal, calibrated=calibrated
    )
    return result | dict(
        degree=degree,
        support=support,
        convention=convention,
        intervals=tuple(bounds),
        means=np.asarray(means),
        terms=terms,
    )
