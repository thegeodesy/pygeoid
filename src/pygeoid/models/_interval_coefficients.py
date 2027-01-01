"""Independent packed coefficient interval means and signed source weights."""

from thegeodesy.numerics import Harmonics, harmonic_size

from ._mean_factors import _mean_segments


def _interval_coefficients(degree, entries, *, start, end):
    """Entries in packed order: pairs of C/S sequences of (ID, segment)."""
    if type(degree) is not int or not 0 <= degree <= 2190:
        raise ValueError("Invalid degree")
    c, s, responses = [], [], []
    for pair in entries:
        if len(pair) != 2:
            raise ValueError("Expected C/S entry")
        row = []
        for channel, terms in zip((c, s), pair, strict=True):
            ids, segments = zip(*terms, strict=True)
            if any(i is None or (isinstance(i, str) and not i.strip()) for i in ids):
                raise ValueError("Missing term identity")
            mean, _, weights = _mean_segments(segments, start=start, end=end)
            # A gap shorter than one ulp of the full duration can disappear
            # in a sum of intervals. Test the endpoints themselves.
            cursor = float(start)
            for lo, hi in sorted({(float(s[0]), float(s[1])) for s in segments}):
                if hi <= cursor or lo >= end:
                    continue
                if lo > cursor:
                    break
                cursor = hi
            if cursor < end or mean is None:
                raise ValueError("Incomplete coefficient time coverage")
            channel.append(mean)
            row.append(tuple(zip(ids, weights, strict=True)))
        responses.append(tuple(row))
    if len(c) != harmonic_size(degree):
        raise ValueError("Incomplete packed support")
    return Harmonics(c, s), tuple(responses)
