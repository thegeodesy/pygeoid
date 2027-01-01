"""Descriptive regional scores on explicitly matched benchmark support."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from ._height_residuals import _height_residuals, _scaled_deviations


class _RegionalComparison(NamedTuple):
    labels: tuple
    common: np.ndarray
    native: tuple
    exclusions: tuple
    regions: dict
    pooled: dict
    aggregation: str
    aggregate_rms: tuple


def _regional_comparison(
    left,
    right,
    *,
    labels,
    groups,
    native_left,
    native_right,
    common,
    exclusion_reasons,
    aggregation,
):
    """Summarise already aligned, convention-compatible height residuals.

    Parameters
    ----------
    left, right : Quantity
        Signed residual vectors (length), in the declared label order.
    labels : sequence of str
        Unique nonempty benchmark identities.
    groups : sequence of str
        Declared geographic strata, one per benchmark.
    native_left, native_right, common : array_like of bool
        Native eligibility for each model and explicit common support.
        Common must be a subset of both native masks.
    exclusion_reasons : sequence of tuple of str
        Caller evidence for additional common exclusions. Native exclusions
        are also recorded independently.
    aggregation : {'pooled', 'equal-strata'}
        Pooled mean squared error weights each common row equally;
        equal-strata weights each nonempty stratum equally before taking
        the square root. Neither estimates uncertainty.

    Returns
    -------
    _RegionalComparison
        Native and common scores in metres, Pearson residual correlation
        on common support (None if undefined), masks and reason ledger.
        Empty strata remain visible and do not contribute to the score.
    """
    if isinstance(labels, (str, bytes)) or np.ma.is_masked(labels):
        raise ValueError("Explicit benchmark identities required")
    labels = tuple(labels)
    if np.ma.is_masked(groups):
        raise ValueError("Explicit region names required")
    groups = np.asarray(groups, dtype=object)
    n = len(labels)
    if (
        not n
        or any(not isinstance(k, str) or not k.strip() for k in labels)
        or len(set(labels)) != n
        or groups.shape != (n,)
        or np.ma.is_masked(groups)
        or any(not isinstance(g, str) or not g.strip() for g in groups)
    ):
        raise ValueError("Explicit unique labels and region names required")
    if aggregation not in ("pooled", "equal-strata"):
        raise ValueError("Explicit aggregation rule required")

    def checked_mask(mask):
        a = np.asarray(mask)
        if np.ma.is_masked(mask) or a.shape != (n,) or a.dtype != bool:
            raise ValueError("Explicit rowwise boolean mask required")
        return a.copy()

    a, b, shared = map(checked_mask, (native_left, native_right, common))
    if np.any(shared & ~(a & b)):
        raise ValueError("Common support must be eligible in both models")
    reasons = tuple(exclusion_reasons)
    if len(reasons) != n:
        raise ValueError("One reason record per row required")
    ledger = []
    for ok_a, ok_b, ok, reason in zip(a, b, shared, reasons, strict=True):
        if not isinstance(reason, tuple) or any(
            not isinstance(r, str) or not r.strip() for r in reason
        ):
            raise ValueError("Expected tuple of explicit reasons")
        if (ok and reason) or (ok_a and ok_b and not ok and not reason):
            raise ValueError("Inconsistent common exclusion evidence")
        ledger.append(
            reason
            + (() if ok_a else ("left native exclusion",))
            + (() if ok_b else ("right native exclusion",))
        )
    values = []
    for residual, mask in ((left, a), (right, b)):
        m = magnitude_in(residual, u.m)
        if np.ma.is_masked(m) or np.asarray(m).dtype.kind not in "fiu":
            raise ValueError("Real residuals with explicit masks required")
        m = np.asarray(m, dtype=float)
        if m.shape != (n,) or not np.isfinite(m[mask]).all():
            raise ValueError("Invalid eligible residual")
        values.append(m)

    names = tuple(dict.fromkeys(groups))
    empty = dict(count=0, mean=None, centred_rms=None, raw_rms=None)

    def summaries(x, mask):
        if not mask.any():
            return {g: empty.copy() for g in names}, empty.copy()
        # Reuse the existing score convention on already formed residuals;
        # zero placeholders avoid subtracting the observation a second time.
        _, regional, pooled, _ = _height_residuals(
            x * u.m,
            np.zeros(n) * u.m,
            np.zeros(n) * u.m,
            kind="normal-quasigeoid",
            groups=groups,
            valid=mask,
            independent=mask,
            datum_compatible=True,
        )
        for stats in [*regional.values(), pooled]:
            for key in ("mean", "centred_rms", "raw_rms"):
                if stats[key] is not None and not np.isfinite(stats[key].m_as(u.m)):
                    raise ValueError("Unrepresentable residual summary")
        return regional, pooled

    native_stats = [summaries(x, mask) for x, mask in zip(values, (a, b), strict=True)]
    common_stats = [summaries(x, shared) for x in values]

    def correlation(mask):
        if mask.sum() < 2:
            return None
        centred = []
        for x in values:
            y, _ = _scaled_deviations(x[mask])
            norm = np.linalg.norm(y)
            if not norm:
                return None
            centred.append(y / norm)
        return float(np.clip(np.dot(*centred), -1, 1))

    regions = {
        g: dict(
            native=tuple(s[0][g] for s in native_stats),
            common=tuple(s[0][g] for s in common_stats),
            correlation=correlation(shared & (groups == g)),
            status=(
                "empty"
                if not common_stats[0][0][g]["count"]
                else "singleton"
                if common_stats[0][0][g]["count"] == 1
                else "available"
            ),
        )
        for g in names
    }
    pooled = dict(
        native=tuple(s[1] for s in native_stats),
        common=tuple(s[1] for s in common_stats),
        correlation=correlation(shared),
    )
    aggregate = []
    for i in range(2):
        if aggregation == "pooled":
            aggregate.append(pooled["common"][i]["raw_rms"])
        else:
            rms = [
                r["common"][i]["raw_rms"].m_as(u.m)
                for r in regions.values()
                if r["common"][i]["count"]
            ]
            if rms:
                scale = max(rms)
                aggregate.append(
                    (
                        scale * np.sqrt(np.mean((np.asarray(rms) / scale) ** 2))
                        if scale
                        else 0.0
                    )
                    * u.m
                )
            else:
                aggregate.append(None)
    return _RegionalComparison(
        labels,
        shared,
        (a, b),
        tuple(ledger),
        regions,
        pooled,
        aggregation,
        tuple(aggregate),
    )
