"""Linear Bruns height anomaly for explicitly matched potentials."""

from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


class _HeightAnomaly(NamedTuple):
    disturbing: u.Quantity
    datum: u.Quantity
    total: u.Quantity


def _height_anomaly(T, gamma, *, datum=None):
    """Return T/gamma and optional (U0-W0)/gamma, all in metres."""
    potential = u.m**2 / u.s**2
    g = u.m / u.s**2
    if datum is None:
        datum = 0 * potential
    values = [
        magnitude_in(q, unit)
        for q, unit in ((T, potential), (gamma, g), (datum, potential))
    ]
    if any(
        np.ma.is_masked(x)
        or np.asarray(x).dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        for x in values
    ):
        raise ValueError("Invalid same-site quantities")
    if len({np.shape(x) for x in values if np.ndim(x)}) > 1 or any(
        not np.size(x) for x in values
    ):
        raise ValueError("Expected paired sites or scalars")
    t, g, d = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in values))
    if np.any(g <= 0):
        raise ValueError("Normal gravity must be positive")
    with np.errstate(over="raise", invalid="raise"):
        a, b, c = t / g, d / g, (t + d) / g
    return _HeightAnomaly(a * u.m, b * u.m, c * u.m)
