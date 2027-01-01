"""Selected monthly coefficient responses to a shared reference."""

from collections.abc import Mapping
from math import fsum

import numpy as np

from ._spectrum_responses import _source_factor


def _monthly_responses(reference, responses, indices, source_covariance, *, sources):
    """Propagate the weights returned by the monthly mean operation.

    Responses map every month ID to a real coefficient-by-source matrix or
    None for a permanent gap. All matrices share the caller's coefficient
    and source order. Indices select coefficient rows; sources identify
    covariance columns. Residual covariance is month-major, with NaN rows
    and columns for gaps; excluded but observed months retain residuals.
    """
    live, weights, _, diffs, signed = reference
    ids = tuple(key for key, _ in diffs)
    sources = tuple(sources)
    if (
        not isinstance(responses, Mapping)
        or set(responses) != set(ids)
        or not sources
        or len(set(sources)) != len(sources)
        or any(
            key is None
            or (isinstance(key, str) and not key.strip())
            or (isinstance(key, (float, np.floating)) and not np.isfinite(key))
            for key in sources
        )
    ):
        raise ValueError("Explicit month and source support required")
    w = np.asarray(weights)
    ix = np.asarray(indices)
    cov = np.asarray(source_covariance)
    if (
        np.ma.is_masked(weights)
        or hasattr(weights, "units")
        or w.dtype.kind not in "fiu"
        or w.shape != (len(live),)
        or np.any(w < 0)
        or not np.isfinite(w).all()
        or abs(fsum(w) - 1) > 4 * np.finfo(float).eps
        or np.ma.is_masked(indices)
        or hasattr(indices, "units")
        or ix.dtype.kind not in "iu"
        or ix.ndim != 1
        or not ix.size
        or np.any(ix < 0)
        or len(set(ix)) != len(ix)
        or np.ma.is_masked(source_covariance)
        or hasattr(source_covariance, "units")
        or cov.shape != (len(sources),) * 2
        or cov.dtype.kind not in "fiu"
        or not np.isfinite(cov).all()
    ):
        raise ValueError("Invalid weights, selected indices or covariance")
    scale, factor = _source_factor(cov.astype(float))
    arrays = {}
    shape = None
    for (key, model), q in zip(diffs, signed, strict=True):
        raw = responses[key]
        if model is None:
            if raw is not None or q is not None:
                raise ValueError("Responses supplied for permanent gap")
            continue
        a = np.asarray(raw)
        if (
            raw is None
            or q is None
            or hasattr(raw, "units")
            or np.ma.is_masked(raw)
            or a.ndim != 2
            or a.dtype.kind not in "fiu"
            or a.shape[1] != len(sources)
            or np.any(ix >= a.shape[0])
            or not np.isfinite(a).all()
            or (shape is not None and shape != a.shape)
        ):
            raise ValueError("Invalid coefficient response matrix")
        shape = a.shape
        arrays[key] = a[ix].astype(float)
    if tuple(arrays) != tuple(live):
        raise ValueError("Inconsistent reference support")
    # Centre before subtraction to retain exact cancellation of shared modes.
    active = np.stack(
        [arrays[key] for key, weight in zip(live, w, strict=True) if weight > 0]
    )
    anchor = np.clip(0.0, active.min(axis=0), active.max(axis=0))
    # Match the compensated sum in _monthly_mean even when signed source
    # responses almost cancel. The selected support is deliberately small.
    weighted = (active - anchor) * w[w > 0, None, None]
    offset = np.empty_like(anchor)
    for i, j in np.ndindex(anchor.shape):
        offset[i, j] = fsum(weighted[:, i, j])
    ref = anchor + offset
    residual = np.full((len(ids), ix.size, len(sources)), np.nan)
    valid = np.array([key in arrays for key in ids])
    for i, key in enumerate(ids):
        if valid[i]:
            residual[i] = (arrays[key] - anchor) - offset

    def propagate(matrix):
        with np.errstate(invalid="ignore", over="ignore"):
            projected = (matrix * scale) @ factor
            result = projected @ projected.T
        if not np.isfinite(result).all() or np.any(
            (np.diag(result) == 0) & np.any(projected != 0, axis=1)
        ):
            raise ValueError("Unrepresentable covariance")
        return result

    rcov = propagate(residual[valid].reshape(-1, len(sources)))
    ref_cov = propagate(ref)
    keep = np.repeat(valid, ix.size)
    full = np.full((keep.size, keep.size), np.nan)
    full[np.ix_(keep, keep)] = rcov
    return dict(
        ids=ids,
        sources=sources,
        indices=ix.copy(),
        reference_response=ref,
        residual_response=residual,
        reference_covariance=ref_cov,
        residual_covariance=full,
        missing=~valid,
    )
