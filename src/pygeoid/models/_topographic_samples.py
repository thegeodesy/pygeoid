"""Paired bilinear sampling of explicit geoid-relative nodal heights."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, magnitude_in
from thegeodesy.referencing.heights import Height, HeightOffset, VerticalReference

from ._gravity import _ids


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


@dataclass(frozen=True, slots=True)
class _ComputationHeights:
    """Labelled effective ellipsoidal heights and the selected surface rule."""

    samples: ObservationVector
    reference: VerticalReference
    policy: str
    surface: str | None


def _sample_mask(value, shape):
    mask = np.asarray(value)
    if np.ma.is_masked(value) or mask.dtype != bool or mask.shape != shape:
        raise ValueError("Expected explicit aligned sample mask")
    return mask.copy()


def _height_values(value, shape, mask, *, scalar=False):
    raw = magnitude_in(value, u.m)
    if (
        np.ma.is_masked(raw)
        or np.asarray(raw).dtype.kind not in "fiu"
        or np.shape(raw) not in (((), shape) if scalar else (shape,))
    ):
        raise ValueError("Invalid height units or sample dimensions")
    values = np.broadcast_to(np.asarray(raw, dtype=float), shape)
    if not np.isfinite(values[~mask]).all():
        raise ValueError("Unmasked nonfinite height")
    return np.where(mask, 0, values)


def _resolve_computation_heights(
    ids,
    *,
    policy,
    target,
    fixed=None,
    topography=None,
    offset=None,
    geoid=None,
    surface=None,
    ocean=None,
):
    """Resolve effective ellipsoidal heights in the declared site order.

    Policy is 'ellipsoid', 'fixed' or 'topography'. A fixed scalar Height
    already denotes the final evaluation height in target. Topography is
    (IDs, length vector, VerticalReference, missing mask), e.g. the output
    of nodal sampling with its declared reference. Offset is a scalar or
    aligned length vector upwards from that surface. A geoid term is
    (IDs, HeightOffset, missing mask) with explicit orthometric source and
    target ellipsoidal references, and one separation per site. An already
    ellipsoidal terrain must not receive this term again.

    Surface is 'signed' (keep terrain depths) or 'ocean-surface' (set only
    caller-identified ocean sites to zero orthometric height before adding
    the geoid term and offset). No sea or land status is inferred by sign.
    Masked values are placeholders, never physical zero heights. Masks of
    unavailable terrain and conversion terms are combined, not filled.
    """
    ids = _ids(ids)
    shape = (len(ids),)
    if not isinstance(target, VerticalReference) or target.kind != "ellipsoidal":
        raise ValueError("Explicit ellipsoidal target reference required")
    mask = np.zeros(shape, dtype=bool)
    if policy in ("ellipsoid", "fixed"):
        if any(x is not None for x in (topography, offset, geoid, surface, ocean)):
            raise ValueError("Final height policy cannot receive an additional offset")
        if policy == "ellipsoid":
            if fixed is not None:
                raise ValueError("Ellipsoid policy requires zero height")
            values = Quantity.exact(np.zeros(shape) * u.m)
        else:
            if (
                not isinstance(fixed, Height)
                or fixed.reference != target
                or fixed.values.nominal.shape
            ):
                raise ValueError("Expected fixed scalar height in target reference")
            values = fixed.values * np.ones(shape)
    elif policy == "topography":
        if fixed is not None or topography is None or offset is None:
            raise ValueError("Expected terrain and one explicit vertical offset")
        labels, terrain, reference, missing = topography
        if _ids(labels) != ids or not isinstance(reference, VerticalReference):
            raise ValueError("Invalid terrain site or datum declaration")
        mask = _sample_mask(missing, shape)
        if geoid is not None:
            keys, separation, absent = geoid
            if (
                _ids(keys) != ids
                or not isinstance(separation, HeightOffset)
                or reference.kind != "orthometric"
                or separation.source != reference
                or separation.target != target
                or separation.delta.nominal.shape != shape
            ):
                raise ValueError("Incompatible geoid datum or duplicate conversion")
            mask |= _sample_mask(absent, shape)
        elif reference != target or reference.tide is None:
            raise ValueError("Require compatible datum or supplied geoid conversion")
        heights = _height_values(terrain, shape, mask)
        if surface == "ocean-surface":
            if reference.kind != "orthometric" or geoid is None:
                raise ValueError("Ocean surface requires orthometric terrain and geoid")
            heights[_sample_mask(ocean, shape)] = 0
        elif surface != "signed" or ocean is not None:
            raise ValueError("Explicit signed or ocean surface policy required")
        height = Height(heights * u.m, reference)
        if geoid is not None:
            height = separation.apply(height)
        step = _height_values(offset, shape, mask, scalar=True)
        values = (height.values + Quantity.exact(step * u.m)) * (~mask)
    else:
        raise ValueError("Unknown computation height policy")
    return _ComputationHeights(
        ObservationVector(ids, values, mask), target, policy, surface
    )
