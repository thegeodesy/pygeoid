"""Explicit geographic coordinates of a registered cropped raster."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _topography_nodes(
    bounds, shape, spacing, *, registration, vertical_reference, seam
):
    """Return latitude and longitude node axes with original row direction.

    bounds are (first latitude edge, last latitude edge, first longitude
    edge, last longitude edge) in angular units. Pixel bounds are cell edges.
    A duplicate seam is permitted only for gridline registration.
    """

    def angles(value):
        raw = magnitude_in(value, u.deg)
        if np.ma.is_masked(raw) or np.asarray(raw).dtype.kind not in "fiu":
            raise ValueError("Expected unmasked real angles")
        return np.asarray(raw, dtype=float)

    b, d = angles(bounds), angles(spacing)
    if (
        registration not in ("gridline", "pixel")
        or vertical_reference != "geoid"
        or seam not in ("none", "duplicate")
    ):
        raise ValueError(
            "Explicit supported registration, geoid reference and seam required"
        )
    if (
        len(shape) != 2
        or any(type(n) is not int or n < 2 for n in shape)
        or b.shape != (4,)
        or d.shape != (2,)
        or not np.isfinite(b).all()
        or not np.isfinite(d).all()
        or not np.allclose(abs(d), 1 / 60, rtol=0, atol=1e-15)
    ):
        raise ValueError("Invalid raster bounds or one-arcminute spacing")
    count = np.asarray(shape) - (registration == "gridline")
    # Bound both axes before allocating nodes, including the outer edges
    # of pixel-registered cells.
    if np.any(abs(b[:2]) > 90) or count[0] > 180 * 60 or count[1] > 360 * 60:
        raise ValueError("Invalid geographic raster")
    if not np.allclose(b[1::2] - b[::2], count * d, rtol=0, atol=1e-12):
        raise ValueError("Inconsistent raster extent")
    if (seam == "duplicate") != (registration == "gridline" and count[1] == 360 * 60):
        raise ValueError("Inconsistent raster seam")
    offset = 0.5 if registration == "pixel" else 0
    y = b[0] + (np.arange(shape[0]) + offset) * d[0]
    x = b[2] + (np.arange(shape[1]) + offset) * d[1]
    if registration == "gridline":
        y[-1], x[-1] = b[1], b[3]
    if seam == "duplicate":
        x[-1] = x[0] + np.copysign(360, d[1])
    if np.any(abs(y) > 90) or abs(x[-1] - x[0]) > 360:
        raise ValueError("Invalid geographic raster")
    return y * u.deg, x * u.deg


def _registered_samples(
    bounds, spacing, heights, blocks, *, registration, vertical_reference, seam, missing
):
    """Yield supplied node blocks with separate geoid-relative sampled heights."""
    from pygeoid.models._topographic_samples import _topographic_samples

    shape = heights.shape
    y, x = _topography_nodes(
        bounds,
        shape,
        spacing,
        registration=registration,
        vertical_reference=vertical_reference,
        seam=seam,
    )
    for block in blocks:
        values, mask = _topographic_samples(
            y,
            x,
            heights,
            block["latitude"],
            block["unwrapped"],
            registration="node",
            periodic=seam == "duplicate",
            missing=missing,
        )
        absent = np.asarray(block["missing"])
        if (
            np.ma.is_masked(block["missing"])
            or absent.dtype != bool
            or absent.shape != mask.shape
        ):
            raise ValueError("Expected one missing flag per sample")
        mask = mask | absent
        yield block, np.where(mask, np.nan, values.m_as(u.m)) * u.m, mask
