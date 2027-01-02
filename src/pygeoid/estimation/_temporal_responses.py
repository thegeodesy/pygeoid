"""Joint signed covariance of selected dated coefficient responses."""

from collections.abc import Mapping
from math import fsum

import numpy as np

from ._spectrum_responses import _source_factor


def _numerical(value):
    if (
        hasattr(value, "units")
        or np.ma.is_masked(value)
        or np.asarray(value).dtype.kind not in "fiu"
    ):
        raise ValueError("Expected unmasked real numerical magnitudes")
    original = np.asarray(value)
    with np.errstate(over="ignore", under="ignore"):
        converted = np.asarray(original, dtype=float)
    if np.any((original != 0) & (converted == 0)) or np.any(
        np.isfinite(original) & ~np.isfinite(converted)
    ):
        raise ValueError("Unrepresentable numerical response or covariance")
    return converted


def _identity(value):
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError("Expected a hashable source identity") from exc
    if (
        value is None
        or isinstance(value, str)
        and not value.strip()
        or isinstance(value, (float, np.floating))
        and not np.isfinite(value)
    ):
        raise ValueError("Missing source identity")
    return value


def _epoch_response_row(weights, *, base_id, term_ids):
    """Label one C or S response row of the existing epoch assembler.

    The assembler supplies signed term factors in order, not identities or
    the constant base factor. Explicitly supply the selected window's base
    and channel-specific term IDs; never infer identities from amplitudes.
    """
    weights = _numerical(weights)
    ids = tuple(map(_identity, term_ids))
    if weights.shape != (len(ids),) or not np.isfinite(weights).all():
        raise ValueError("Invalid epoch response factors or identities")
    return ((_identity(base_id), 1.0), *zip(ids, weights, strict=True))


def _temporal_responses(rows, *, source_ids, formal, calibrated):
    """Return joint coefficient responses and separate covariance assumptions.

    Rows is an ordered mapping of selected output labels to (source ID,
    signed factor) sequences, e.g. one channel from the interval assembler,
    or a labelled epoch row. Repeat a source ID to combine signed changes
    before propagation. A contrast may be supplied as a row of concatenated
    positive and negative factors from the constituent outputs.

    Source IDs explicitly declare covariance column order. Formal and
    calibrated matrices use the numerical native term-amplitude basis
    (e.g. coefficient per year for a trend). Both are explicitly supplied:
    None means no such information, NaN entries in a matrix mean unknown
    covariance, and zeros mean explicitly known zero covariance. A diagonal
    matrix is an explicit uncorrelated-source assumption. No covariance is
    inferred from coefficient sigmas. Output covariance is dimensionless
    squared coefficients. An unknown entry affecting an output is flagged
    by NaN, but exact signed cancellation removes that dependence.
    For partial declarations with unknown cross terms between known
    variances, only pairwise consistency is checked.
    """
    sources = tuple(map(_identity, source_ids))
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Expected unique source identities")
    if not isinstance(rows, Mapping) or not rows:
        raise ValueError("Expected labelled selected response rows")
    columns = {source: i for i, source in enumerate(sources)}
    labels = tuple(map(_identity, rows))
    j = np.zeros((len(labels), len(sources)))
    for i, row in enumerate(rows.values()):
        grouped = {}
        for key, factor in row:
            if _identity(key) not in columns:
                raise ValueError("Undeclared source identity")
            x = _numerical(factor)
            if x.ndim or not np.isfinite(x):
                raise ValueError("Expected a finite signed factor")
            grouped.setdefault(key, []).append(float(x))
        for key, terms in grouped.items():
            try:
                j[i, columns[key]] = fsum(terms)
            except OverflowError as exc:
                raise ValueError("Unrepresentable temporal response") from exc
    return dict(
        rows=labels,
        source_ids=sources,
        response=j,
        formal=_joint_covariance(j, formal),
        calibrated=_joint_covariance(j, calibrated),
    )


def _joint_covariance(j, covariance):
    if covariance is None:
        return None
    cov = _numerical(covariance)
    if (
        cov.shape != (j.shape[1],) * 2
        or np.isinf(cov).any()
        or not np.array_equal(cov, cov.T, equal_nan=True)
        or np.any(np.diag(cov) < 0)
    ):
        raise ValueError("Invalid explicit source covariance")
    if np.isfinite(cov).all():
        std, factor = _source_factor(cov)
        with np.errstate(over="ignore", invalid="ignore"):
            projected = (j * std) @ factor
            result = projected @ projected.T
        if not np.isfinite(result).all() or np.any(
            (np.diag(result) == 0) & np.any(projected != 0, axis=1)
        ):
            raise ValueError("Unrepresentable joint covariance")
        return result

    # A missing variance must not hide indefiniteness in a known block.
    # Validate all sources with declared variances together when possible.
    # If cross terms are missing, check pairs only. No PSD completion or
    # independence assumption is made for unknown entries.
    zero_rows = cov[np.diag(cov) == 0]
    if np.any(zero_rows[np.isfinite(zero_rows)] != 0):
        raise ValueError("Nonzero covariance for zero variance")
    known = np.isfinite(np.diag(cov))
    block = cov[np.ix_(known, known)]
    if block.size and np.isfinite(block).all():
        _source_factor(block)
    else:
        for a in range(len(block)):
            for b in range(a):
                if np.isfinite(block[a, b]):
                    _source_factor(block[np.ix_([a, b], [a, b])])
    result = np.zeros((len(j), len(j)))
    for a in range(len(j)):
        for b in range(a + 1):
            left, right = j[a], j[b]
            with np.errstate(over="raise", invalid="raise", under="raise"):
                try:
                    # Combine both occurrences of shared symmetric matrix
                    # entries before checking whether they are unknown.
                    terms = np.outer(left, right)
                    upper = np.triu(terms + terms.T, 1) + np.diag(np.diag(terms))
                    active = upper != 0
                    if np.isnan(cov[active]).any():
                        value = np.nan
                    else:
                        value = fsum(upper[active] * cov[active])
                except (FloatingPointError, OverflowError) as exc:
                    raise ValueError("Unrepresentable joint covariance") from exc
            if a == b and value < 0:
                raise ValueError("Invalid explicit source covariance")
            result[a, b] = result[b, a] = value
    return result
