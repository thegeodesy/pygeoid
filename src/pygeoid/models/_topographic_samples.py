"""Paired bilinear sampling of explicit geoid-relative nodal heights."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _topographic_samples(
    latitudes,
    longitudes,
    heights,
    latitude,
    longitude,
    *,
    registration,
    periodic,
    missing,
):
    """Return heights in metres and a True-for-missing mask.

    Axes are angular quantities in either order. Only node registration
    is supported. A periodic longitude axis must explicitly include the
    duplicate seam with identical heights and masks.
    """
    if registration != "node" or type(periodic) is not bool:
        raise ValueError("Explicit node registration and periodic policy required")
    if np.ma.is_masked(missing):
        raise ValueError("Ambiguous missing mask")

    def values(v, unit):
        raw = magnitude_in(v, unit)
        if np.ma.is_masked(raw) or np.asarray(raw).dtype.kind not in "fiu":
            raise ValueError("Expected real values and a separate missing mask")
        return np.asarray(raw, dtype=float)

    y, x, py, px = (
        values(v, u.deg) for v in (latitudes, longitudes, latitude, longitude)
    )
    z = values(heights, u.m)
    mask = np.asarray(missing)
    if (
        y.ndim != 1
        or x.ndim != 1
        or min(y.size, x.size) < 2
        or z.shape != (y.size, x.size)
        or mask.shape != z.shape
        or mask.dtype != bool
        or py.shape != px.shape
    ):
        raise ValueError("Incompatible grid shape")
    if not all(np.isfinite(v).all() for v in (x, y, px, py)):
        raise ValueError("Nonfinite grid coordinates")
    if y[0] > y[-1]:
        y, z, mask = y[::-1], z[::-1], mask[::-1]
    if x[0] > x[-1]:
        x, z, mask = x[::-1], z[:, ::-1], mask[:, ::-1]
    if (
        np.any(np.diff(y) <= 0)
        or np.any(np.diff(x) <= 0)
        or y[0] < -90
        or y[-1] > 90
        or x[-1] - x[0] > 360
    ):
        raise ValueError("Invalid grid axes")
    # Every longitude at an exact pole represents the same physical point.
    for k in (0, -1):
        if abs(y[k]) == 90 and (
            np.any(mask[k] != mask[k, 0])
            or (not mask[k, 0] and np.any(z[k] != z[k, 0]))
        ):
            raise ValueError("Inconsistent pole heights or masks")
    if periodic:
        if (
            x[-1] - x[0] != 360
            or not np.array_equal(mask[:, 0], mask[:, -1])
            or not np.array_equal(z[:, 0][~mask[:, 0]], z[:, -1][~mask[:, -1]])
        ):
            raise ValueError("Inconsistent periodic seam")
        px = (px - x[0]) % 360 + x[0]
    elif x[-1] - x[0] == 360:
        raise ValueError("Duplicate seam requires periodic policy")
    if np.any(~np.isfinite(z[~mask])):
        raise ValueError("Unmasked nonfinite height")
    outside = (py < y[0]) | (py > y[-1]) | (px < x[0]) | (px > x[-1])
    i = np.clip(np.searchsorted(y, py, side="right") - 1, 0, len(y) - 2)
    j = np.clip(np.searchsorted(x, px, side="right") - 1, 0, len(x) - 2)
    a = np.clip((py - y[i]) / (y[i + 1] - y[i]), 0, 1)
    b = np.clip((px - x[j]) / (x[j + 1] - x[j]), 0, 1)
    out = np.zeros(py.shape)
    invalid = outside.copy()
    for di, dj, w in (
        (0, 0, (1 - a) * (1 - b)),
        (1, 0, a * (1 - b)),
        (0, 1, (1 - a) * b),
        (1, 1, a * b),
    ):
        m = mask[i + di, j + dj]
        invalid |= m & (w != 0)
        out += w * np.where(m, 0, z[i + di, j + dj])
    return np.where(invalid, np.nan, out) * u.m, invalid
