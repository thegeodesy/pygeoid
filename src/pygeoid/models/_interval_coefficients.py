"""Independent packed coefficient interval means and signed source weights."""

from typing import NamedTuple

from thegeodesy.numerics import Harmonics, harmonic_size

from ._mean_factors import _mean_segments


class _IntervalTerm(NamedTuple):
    identity: object
    window: tuple[float, float]
    active_window: tuple[float, float] | None
    kind: str
    origin: float
    period: float | None
    weight: float


class _IntervalAssembly(NamedTuple):
    harmonics: Harmonics
    responses: tuple
    interval: tuple[float, float]
    terms: tuple


def _interval_coefficients(degree, entries, *, start, end, retain_metadata=False):
    """Entries in packed order: pairs of C/S sequences of (ID, segment).

    Each segment is (start, end, kind, amplitude, origin, period) in
    caller-declared numerical years. Full coverage is required per
    coefficient. The default return is the harmonics and signed
    response weights in input order. With retain_metadata=True also
    retain the requested interval and per-term original and clipped
    windows, origins, kinds and periods; inactive terms retain a
    None active window and zero weight. Repeated IDs are not merged.
    """
    if type(retain_metadata) is not bool:
        raise ValueError("Expected explicit metadata flag")
    if type(degree) is not int or not 0 <= degree <= 2190:
        raise ValueError("Invalid degree")
    c, s, responses = [], [], []
    metadata = []
    for pair in entries:
        if len(pair) != 2:
            raise ValueError("Expected C/S entry")
        row = []
        details = []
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
            if retain_metadata:
                terms = []
                for identity, segment, weight in zip(
                    ids, segments, weights, strict=True
                ):
                    lo, hi, kind, _, origin, period = segment
                    window = float(lo), float(hi)
                    left, right = (
                        max(float(start), window[0]),
                        min(float(end), window[1]),
                    )
                    terms.append(
                        _IntervalTerm(
                            identity,
                            window,
                            (left, right) if left < right else None,
                            kind,
                            float(origin),
                            None if period is None else float(period),
                            float(weight),
                        )
                    )
                details.append(tuple(terms))
        if retain_metadata:
            metadata.append(tuple(details))
        responses.append(tuple(row))
    if len(c) != harmonic_size(degree):
        raise ValueError("Incomplete packed support")
    result = Harmonics(c, s), tuple(responses)
    if retain_metadata:
        return _IntervalAssembly(*result, (float(start), float(end)), tuple(metadata))
    return result
