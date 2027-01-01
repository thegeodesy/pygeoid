"""Explicit hard and gentle degree transfer factors."""

from numbers import Integral

import numpy as np


def _degree_taper(first, last, *, cutoff, transition_width):
    """Return labels and weights over inclusive retained degrees.

    Hard cutoff includes cutoff. A positive transition falls from unity
    at cutoff to zero at cutoff + transition_width, inclusive. The
    squared quadratic is the numerically factored form of equation (6)
    in Barthelmes, Low Pass Filtering of Gravity Field Models:
    https://icgem.gfz.de/docs/gentlecut_engl.pdf.
    No service default or automatic cutoff is assumed.
    """
    if any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral)
        for n in (first, last, cutoff, transition_width)
    ):
        raise ValueError("Expected integer degrees")
    first, last, cutoff, transition_width = map(
        int, (first, last, cutoff, transition_width)
    )
    if (
        not 0 <= first <= cutoff <= last <= 2190
        or not 0 <= transition_width <= last - cutoff
    ):
        raise ValueError("Unsupported degree range or transition")
    n = np.arange(first, last + 1)
    if transition_width == 0:
        return n, (n <= cutoff).astype(float)
    x = np.clip((n - cutoff) / transition_width, 0, 1)
    return n, (1 - x * x) ** 2
