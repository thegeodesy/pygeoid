"""Assemble an explicit packed epoch from selected coefficient windows."""

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_size

from ._temporal_factors import _temporal_sum, _years


def _epoch_coefficients(degree, entries, *, year, convention):
    """Each packed entry contains (start, end, base, terms) windows.

    None endpoints denote an explicitly static entry. Years must already
    use the caller's declared convention.
    """
    if (
        not isinstance(convention, str)
        or not convention.strip()
        or type(degree) is not int
        or not 0 <= degree <= 2190
    ):
        raise ValueError("Invalid epoch declaration")

    def instant(value):
        t = _years(value)
        if t.ndim or not np.isfinite(t):
            raise ValueError("Expected a finite scalar year")
        return float(t)

    year = instant(year)
    c, s, responses = [], [], []
    for windows in entries:
        selected = []
        spans = []
        for lo, hi, base, terms in windows:
            if lo is None and hi is None:
                lo, hi = -np.inf, np.inf
            else:
                lo, hi = instant(lo), instant(hi)
            if lo >= hi:
                raise ValueError("Invalid coefficient window")
            spans.append((lo, hi))
            if lo <= year < hi:
                selected.append((base, terms))
        spans.sort()
        if any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
            raise ValueError("Overlapping coefficient windows")
        if len(selected) != 1:
            raise ValueError("Missing or ambiguous coefficient window")
        value, weights = _temporal_sum(*selected[0], year=year)
        c.append(value[0])
        s.append(value[1])
        responses.append(weights)
    if len(c) != harmonic_size(degree):
        raise ValueError("Incomplete packed support")
    return Harmonics(c, s), tuple(responses)
