"""Area-weighted means on caller-supplied physical cell support."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _basin_mean(
    values,
    areas,
    fractions,
    missing,
    *,
    cell_ids,
    minimum_coverage,
    retain_invalid=False,
):
    """Return mean, valid-area fraction, effective area and linear weights.

    Cell IDs must uniquely identify physical cells (including the seam).
    True in missing excludes a sample. Zero-area cells carry zero weight.
    """
    if not isinstance(values, u.Quantity):
        raise TypeError("Explicit field units required")
    raw = values.magnitude, magnitude_in(areas, u.m**2), fractions
    if (
        hasattr(fractions, "units")
        or np.ma.is_masked(missing)
        or any(np.ma.is_masked(v) or np.asarray(v).dtype.kind not in "fiu" for v in raw)
    ):
        raise ValueError("Expected real magnitudes and explicit missing mask")
    x, a, f = (np.asarray(v, dtype=float) for v in raw)
    mask = np.asarray(missing)
    if isinstance(cell_ids, (str, bytes, set, frozenset, dict)) or np.ma.is_masked(
        cell_ids
    ):
        raise ValueError("Require ordered physical cell IDs")
    ids = tuple(cell_ids)
    for key in ids:
        parts = key if isinstance(key, tuple) else (key,)
        if not parts or any(
            part is None
            or (isinstance(part, str) and not part.strip())
            or (isinstance(part, (float, np.floating)) and not np.isfinite(part))
            for part in parts
        ):
            raise ValueError("Invalid physical cell ID")
    if (
        x.ndim != 1
        or any(v.shape != x.shape for v in (a, f, mask))
        or mask.dtype != bool
        or len(ids) != x.size
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid support or duplicate physical cells")
    if (
        not np.isfinite(a).all()
        or np.any(a < 0)
        or not np.isfinite(f).all()
        or np.any((f < 0) | (f > 1))
        or not 0 <= minimum_coverage <= 1
    ):
        raise ValueError("Invalid area, fraction or coverage")
    weights = a * f
    active = (~mask) & (weights > 0)
    effective = weights[active].sum()
    total = effective + weights[mask].sum()
    if not np.isfinite(total) or not total:
        raise ValueError("Insufficient basin coverage")
    if not np.isfinite(x[active]).all():
        raise ValueError("Unmasked nonfinite value")
    w = np.zeros_like(weights)
    if not effective or effective / total < minimum_coverage:
        if retain_invalid:
            return None, effective / total, effective * u.m**2, w
        raise ValueError("Insufficient basin coverage")
    w[active] = weights[active] / effective
    return (
        (w[active] @ x[active]) * values.units,
        effective / total,
        effective * u.m**2,
        w,
    )


def _monthly_basin(rows, areas, fractions, *, cell_ids, minimum_coverage, unit):
    """Return mean, coverage, effective area and weights by supplied month.

    A missing month returns None. Insufficient support gives a None mean
    and zero weights with the observed area and coverage.
    """
    if isinstance(cell_ids, (str, bytes, set, frozenset, dict)) or np.ma.is_masked(
        cell_ids
    ):
        raise ValueError("Require ordered physical cell IDs")
    out = {}
    ids = tuple(cell_ids)
    for month, values, missing in rows:
        if month in out:
            raise ValueError("Duplicate month")
        if values is None:
            if missing is not None:
                raise ValueError("Missing month has no mask")
            out[month] = None
            continue
        out[month] = _basin_mean(
            values.to(unit),
            areas,
            fractions,
            missing,
            cell_ids=ids,
            minimum_coverage=minimum_coverage,
            retain_invalid=True,
        )
    return out
