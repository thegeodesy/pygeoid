"""Explicit regular geographic grid axes, without evaluation."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class _GridAxes:
    requested: tuple
    longitude: np.ndarray
    latitude: np.ndarray
    sampled_unwrapped: tuple


def _degrees(value):
    """Keep decimal endpoints exact while counting nodes."""
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Expected decimal-degree parameters") from exc
    if not number.is_finite() or not isfinite(float(number)):
        raise ValueError("Expected finite decimal-degree parameters")
    if not number:
        return Fraction(0)
    if float(number) == 0:
        raise ValueError("Angle below binary64 precision")
    return Fraction(number)


def _grid_axes(
    west,
    east,
    south,
    north,
    lon_step,
    lat_step,
    *,
    latitude_order,
    endpoint,
    seam,
    wrap,
    max_nodes,
    registration="node",
):
    """Compute ordered axes from decimal-degree limits and explicit choices.

    endpoint is 'inclusive' (only aligned endpoint), 'exclusive', or
    'require-aligned'. seam is 'keep' or 'drop' for a full circle. wrap
    is 'none', 'cross-antimeridian' (unwrapped output), or 'minus180'
    (wrapped output). Centre registration requires whole cells and
    omits the repeated seam. The count budget is checked before allocating.
    """
    w, e, s, n, dx, dy = map(_degrees, (west, east, south, north, lon_step, lat_step))
    if (
        not -90 <= s <= n <= 90
        or dx <= 0
        or dy <= 0
        or not -180 <= w <= 360
        or not -180 <= e <= 360
    ):
        raise ValueError("Invalid geographic grid bounds or steps")
    if (
        latitude_order not in ("ascending", "descending")
        or endpoint not in ("inclusive", "exclusive", "require-aligned")
        or seam not in ("keep", "drop")
        or wrap not in ("none", "cross-antimeridian", "minus180")
    ):
        raise ValueError("Invalid explicit sampling choice")
    if type(max_nodes) is not int or max_nodes <= 0:
        raise ValueError("Expected positive node budget")
    requested = (west, east, south, north)
    if e < w and wrap != "none":
        e += 360
    if not 0 <= e - w <= 360:
        raise ValueError("Invalid longitude arc")

    if registration == "centre":
        if (
            endpoint != "require-aligned"
            or seam != "drop"
            or (e - w) % dx
            or (n - s) % dy
            or w == e
            or n == s
        ):
            raise ValueError(
                "Centre registration requires complete cells and no repeated seam"
            )
        w, e, s, n = w + dx / 2, e - dx / 2, s + dy / 2, n - dy / 2
    elif registration != "node":
        raise ValueError("Unknown grid registration")

    def count(span, step):
        q, rem = divmod(span, step)
        if endpoint == "require-aligned" and rem:
            raise ValueError("Endpoint is not aligned")
        return int(q) + (1 if rem or endpoint != "exclusive" else 0)

    nx, ny = count(e - w, dx), count(n - s, dy)
    if e - w == 360 and (nx - 1) * dx == 360 and seam == "drop":
        nx -= 1
    if nx <= 0 or ny <= 0 or nx * ny > max_nodes:
        raise ValueError("Empty grid or node budget exceeded")
    # Exact rational index products, then one conversion per coordinate.
    lon = np.fromiter((float(w + i * dx) for i in range(nx)), float, count=nx)
    lat = np.fromiter((float(s + i * dy) for i in range(ny)), float, count=ny)
    sampled = (float(w), float(w + (nx - 1) * dx), float(s), float(s + (ny - 1) * dy))
    if wrap == "minus180":
        lon = np.fromiter(
            (float((w + i * dx + 180) % 360 - 180) for i in range(nx)), float, count=nx
        )
    if np.any(np.diff(lat) <= 0) or np.any(np.diff(lon) == 0):
        raise ValueError("Grid spacing below coordinate precision")
    if latitude_order == "descending":
        lat = lat[::-1]
    return _GridAxes(requested, lon, lat, sampled)
