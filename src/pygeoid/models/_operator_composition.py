"""Composition of explicitly labelled sparse coefficient transfers."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_matrix, diags, issparse

from ._operator_support import _labels, _operator_support


def _band_order(order, band):
    keys = _labels(order)
    if (
        not isinstance(band, tuple)
        or len(band) != 2
        or any(type(n) is not int for n in band)
        or not 0 <= band[0] <= band[1]
    ):
        raise ValueError("Expected explicit inclusive degree band")
    if (
        any(
            not isinstance(key, tuple)
            or len(key) != 3
            or key[0] not in ("C", "S")
            or type(key[1]) is not int
            or type(key[2]) is not int
            or not band[0] <= key[1] <= band[1]
            or not 0 <= key[2] <= key[1]
            or (key[0] == "S" and key[2] == 0)
            for key in keys
        )
        or len(keys) != (band[1] + 1) ** 2 - band[0] ** 2
    ):
        raise ValueError("Coefficient identities must cover the declared band")
    return keys


def _rows(matrix, size):
    if not issparse(matrix) or matrix.shape != (size, size):
        raise ValueError("Expected sparse transfer on the declared band")
    coo = matrix.tocoo()
    if coo.dtype.kind not in "fiu" or not np.isfinite(coo.data).all():
        raise ValueError("Expected finite real transfer weights")
    result = [dict() for _ in range(size)]
    for i, j, value in zip(coo.row, coo.col, coo.data, strict=True):
        # Preserve exact signed sums of represented input weights, even
        # when duplicate coordinates or cancellation span many paths.
        weight = (
            Fraction(int(value))
            if coo.dtype.kind in "iu"
            else Fraction(*value.as_integer_ratio())
        )
        row = result[i]
        row[j] = row.get(j, Fraction(0)) + weight
    return [{j: v for j, v in row.items() if v} for row in result]


@dataclass(frozen=True, slots=True)
class _TransferStage:
    """One supplied sparse transfer with explicit coefficient identities."""

    matrix: object
    input_order: tuple
    output_order: tuple
    band: tuple
    identity: str

    @classmethod
    def degree(cls, order, *, band, factors, identity):
        """Construct a diagonal transfer using one factor per degree."""
        keys = _band_order(order, band)
        if np.ma.isMaskedArray(factors) or hasattr(factors, "units"):
            raise ValueError("Expected dimensionless degree factors")
        weights = np.asarray(factors)
        if (
            weights.dtype.kind not in "fiu"
            or weights.shape != (band[1] - band[0] + 1,)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Expected finite factor for each degree")
        return cls(
            diags(
                [weights[n - band[0]] for _, n, _ in keys],
                format="csr",
                dtype=weights.dtype,
            ),
            keys,
            keys,
            band,
            identity,
        )


@dataclass(frozen=True, slots=True)
class _StageRecord:
    identity: str
    input_order: tuple
    output_order: tuple
    band: tuple


@dataclass(frozen=True, slots=True)
class _ComposedTransfer:
    matrix: csr_matrix
    input_order: tuple
    output_order: tuple
    band: tuple
    history: tuple

    def support(self, *, available, requested, retained=None):
        """Identify dependencies after signed path cancellation."""
        return _operator_support(
            self.matrix,
            input_order=self.input_order,
            output_order=self.output_order,
            available=available,
            requested=requested,
            retained=retained,
        )


def _compose_transfers(first, second, *, prior):
    """Compose two supplied transfers on one explicitly retained band.

    Parameters
    ----------
    first, second : _TransferStage
        Applied in that order. Intermediate coefficient labels may be
        permuted, but both stages must cover the same complete band.
        Identities name the supplied transfers, not inferred products.
    prior : tuple
        Empty history explicitly declaring the original field unfiltered.
        Other histories are unsupported and cannot be silently reset.

    Returns
    -------
    _ComposedTransfer
        Sparse second-after-first transfer and ordered stage records
        including identities, input and output orders, and bands.
        Required inputs are the nonzero composed columns. Exact sums of
        represented weights distinguish cancellation from missing support.
        Nonzero weights that underflow, or overflow, binary64 are refused.

    Notes
    -----
    The result is a coefficient-space operator, not a claim about an
    existing filtered field. Only nonzero sparse paths are traversed;
    the composed transfer may itself have more entries than either stage.

    Examples
    --------
    >>> keys = (("C", 0, 0),)
    >>> a = _TransferStage.degree(keys, band=(0, 0), factors=[2],
    ...                           identity="one")
    >>> b = _TransferStage.degree(keys, band=(0, 0), factors=[-3],
    ...                           identity="two")
    >>> _compose_transfers(a, b, prior=()).matrix[0, 0].item()
    -6.0
    """
    if not isinstance(prior, tuple) or prior:
        raise ValueError("Unsupported prior filter history")
    if any(
        not isinstance(stage, _TransferStage)
        or not isinstance(stage.identity, str)
        or not stage.identity.strip()
        for stage in (first, second)
    ):
        raise ValueError("Explicit transfer stages and identities required")
    if first.identity == second.identity or first.band != second.band:
        raise ValueError("Repeated identity or implicit band change")
    inputs = _band_order(first.input_order, first.band)
    middle = _band_order(first.output_order, first.band)
    second_inputs = _band_order(second.input_order, second.band)
    outputs = _band_order(second.output_order, second.band)
    index = {key: i for i, key in enumerate(middle)}
    permutation = [index[key] for key in second_inputs]
    a, b = _rows(first.matrix, len(inputs)), _rows(second.matrix, len(outputs))
    rows, cols, values = [], [], []
    for i, row in enumerate(b):
        composed = {}
        for j, weight in row.items():
            for k, other in a[permutation[j]].items():
                composed[k] = composed.get(k, Fraction(0)) + weight * other
        for k, exact in composed.items():
            if not exact:
                continue
            try:
                value = float(exact)
            except OverflowError as exc:
                raise ValueError("Unrepresentable composed weight") from exc
            if not value or not np.isfinite(value):
                raise ValueError("Unrepresentable composed weight")
            rows.append(i)
            cols.append(k)
            values.append(value)
    return _ComposedTransfer(
        csr_matrix((values, (rows, cols)), shape=(len(outputs), len(inputs))),
        inputs,
        outputs,
        first.band,
        (
            _StageRecord(first.identity, inputs, middle, first.band),
            _StageRecord(second.identity, second_inputs, outputs, second.band),
        ),
    )
