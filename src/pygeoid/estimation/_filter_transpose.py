"""Pull sparse labelled sensitivities through supplied filter blocks."""

from collections.abc import Mapping, Set
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._filter_operator import _filter_operator


class _FilterTranspose(NamedTuple):
    source: str
    ordering: tuple
    transposed: u.Quantity


def _labels(ordering):
    if isinstance(ordering, (str, bytes, Mapping, Set)) or np.ma.is_masked(ordering):
        raise ValueError("Expected ordered coefficient labels")
    labels = tuple(ordering)
    for key in labels:
        if (
            not isinstance(key, tuple)
            or len(key) != 3
            or type(key[0]) is not str
            or key[0] not in ("C", "S")
            or any(type(v) is not int for v in key[1:])
            or not 0 <= key[2] <= key[1]
            or key[0] == "S"
            and key[2] == 0
        ):
            raise ValueError("Invalid harmonic coefficient label")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate coefficient label")
    return labels


def _filter_transpose(
    blocks, observable, *, ordering, observable_ordering, active, source, unit
):
    """Pull back a sparse regional sensitivity by the supplied transpose.

    Parameters
    ----------
    blocks : iterable of tuple
        Each pair contains ordered (kind, degree, order) labels and the
        dimensionless square filter matrix in that order. Disjoint blocks
        must cover every active label exactly once, with no coupling between
        blocks. The existing small-operator limit applies to each block.
    observable : Quantity
        Sparse output sensitivity, in physical units per dimensionless
        harmonic coefficient. Unlisted active rows have zero sensitivity.
    ordering, observable_ordering : iterable of tuple
        Full coefficient layout and sparse output row labels, respectively.
        Either may differ from the ordered labels within each filter block.
    active : array_like of bool
        Full-layout support (e.g. excluded low degrees or orders are False).
        Excluded coefficients cannot occur in blocks or have nonzero weights.
    source : str
        Supplied filter identity; no provider is inferred.
    unit : Unit
        Explicit physical unit for the returned sensitivity.

    Returns
    -------
    _FilterTranspose
        Identity, full ordering and pulled-back sensitivity in the same units.
        Inactive entries are zero, not a claim of available coefficients.

    Notes
    -----
    For disjoint filter matrices A, the real coefficient inner product
    obeys w.T @ A @ x == (A.T @ w).T @ x. No inverse is taken and no full
    dense matrix is assembled. Missing or overlapping blocks are rejected.

    Examples
    --------
    >>> keys = (("C", 2, 0), ("C", 2, 1))
    >>> blocks = [(keys, [[1, 2], [3, 4]])]
    >>> r = _filter_transpose(
    ...     blocks, [5] * u.cm, ordering=keys, observable_ordering=keys[:1],
    ...     active=[True, True], source="example", unit=u.cm,
    ... )
    >>> r.transposed.m_as(u.cm).tolist()
    [5.0, 10.0]
    """
    keys = _labels(ordering)
    rows = _labels(observable_ordering)
    pos = {key: i for i, key in enumerate(keys)}
    mask = np.asarray(active)
    if (
        not keys
        or np.ma.is_masked(active)
        or mask.shape != (len(keys),)
        or mask.dtype != bool
        or not mask.any()
        or not set(rows) <= pos.keys()
        or not isinstance(source, str)
        or not source.strip()
    ):
        raise ValueError("Invalid observable or coefficient support")
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected explicit observable unit")
    raw = magnitude_in(observable, unit)
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.shape(raw) != (len(rows),)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Invalid sparse observable")
    w = np.zeros(len(keys))
    w[[pos[key] for key in rows]] = raw
    if np.any(w[~mask]):
        raise ValueError("Observable has unavailable coefficient support")

    covered = set()
    result = np.zeros_like(w)
    for labels, matrix in blocks:
        labels = _labels(labels)
        if (
            not labels
            or covered.intersection(labels)
            or not all(key in pos and mask[pos[key]] for key in labels)
        ):
            raise ValueError("Invalid or overlapping filter block labels")
        covered.update(labels)
        indices = [pos[key] for key in labels]
        zeros = np.zeros(len(labels))
        _, _, transpose, _ = _filter_operator(
            matrix,
            zeros,
            ordering=labels,
            operator_ordering=labels,
            active=np.ones(len(labels), bool),
            source=source,
            prior_filter=None,
            responses=zeros[:, None],
        )
        with np.errstate(over="ignore", invalid="ignore"):
            result[indices] = transpose(w[indices])
    if covered != {key for key, keep in zip(keys, mask, strict=True) if keep}:
        raise ValueError("Missing active filter block labels")
    if not np.isfinite(result).all():
        raise ValueError("Unrepresentable transposed sensitivity")
    return _FilterTranspose(source, keys, result * unit)
