"""Paired, independently eligible GNSS and levelling residual summaries."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _height_residuals(
    h, height, prediction, *, kind, groups, valid, independent, datum_compatible
):
    """Return residuals and regional/pooled summaries in metres.

    kind is 'orthometric-geoid' or 'normal-quasigeoid'. Both use h-height-
    prediction. True in valid and independent is eligible. No datum
    transform or automatic overlap detection is performed. Use group names
    or integer IDs consistently.
    """
    if datum_compatible is not True or kind not in (
        "orthometric-geoid",
        "normal-quasigeoid",
    ):
        raise ValueError("Explicit compatible datum and height kind required")
    metres = [magnitude_in(v, u.m) for v in (h, height, prediction)]
    if any(np.ma.is_masked(v) for v in (*metres, groups, valid, independent)) or any(
        np.asarray(v).dtype.kind not in "fiu" for v in metres
    ):
        raise ValueError("Require real heights and explicit validity masks")
    h, H, N = (np.asarray(v, dtype=float) for v in metres)
    # Preserve the distinction between numerical IDs and their spellings.
    group = np.asarray(groups, dtype=object)
    if not (
        all(isinstance(g, str) and g.strip() for g in group.flat)
        or all(
            isinstance(g, (int, np.integer)) and not isinstance(g, bool)
            for g in group.flat
        )
    ):
        raise ValueError("Expected region names or integer region IDs")
    valid, independent = np.asarray(valid), np.asarray(independent)
    if (
        h.ndim != 1
        or any(v.shape != h.shape for v in (H, N, group, valid, independent))
        or valid.dtype != bool
        or independent.dtype != bool
    ):
        raise ValueError("Incompatible paired support")
    eligible = valid & independent
    r = np.full(h.shape, np.nan)
    r[eligible] = h[eligible] - H[eligible] - N[eligible]
    if not eligible.any() or not np.isfinite(r[eligible]).all():
        raise ValueError("No valid finite eligible pairs")

    def stats(x):
        if not len(x):
            return dict(count=0, mean=None, centred_rms=None, raw_rms=None)
        mean = x.mean()
        return dict(
            count=len(x),
            mean=mean * u.m,
            centred_rms=np.sqrt(np.mean((x - mean) ** 2)) * u.m,
            raw_rms=np.sqrt(np.mean(x * x)) * u.m,
        )

    regional = {g: stats(r[eligible & (group == g)]) for g in np.unique(group)}
    pooled = stats(r[eligible])
    centred = (
        np.sqrt(
            sum(
                s["count"] * s["centred_rms"].magnitude ** 2
                for s in regional.values()
                if s["count"]
            )
            / pooled["count"]
        )
        * u.m
    )
    return r * u.m, regional, pooled, centred


def _eligible_residuals(
    h,
    height,
    prediction,
    *,
    rows,
    training,
    withheld_strata,
    training_complete,
    kind,
    groups,
    valid,
    datum_compatible,
):
    """Return eligibility evidence and numerical comparison on eligible rows."""
    from ._height_eligibility import _height_eligibility

    eligible, reasons = _height_eligibility(
        rows,
        training=training,
        withheld_strata=withheld_strata,
        training_complete=training_complete,
    )
    result = _height_residuals(
        h,
        height,
        prediction,
        kind=kind,
        groups=groups,
        valid=valid,
        independent=eligible,
        datum_compatible=datum_compatible,
    )
    reasons = tuple(
        reason if ok else (*reason, "invalid pair")
        for reason, ok in zip(reasons, valid, strict=True)
    )
    return eligible & np.asarray(valid), reasons, result
