"""Resolve a temporal model on an explicitly covered half-open interval."""

from dataclasses import replace
from fractions import Fraction
from math import fsum, isfinite, pi, sin
from typing import NamedTuple

from thegeodesy.numerics import Harmonics

from ._model import GravityModel
from ._temporal_factors import _civil_elapsed


class _MeanTerm(NamedTuple):
    identity: str
    window: tuple
    active_window: tuple | None
    kind: str
    origin: object
    period: float | None
    weight: float


class _ResolvedMean(NamedTuple):
    model: GravityModel
    interval: tuple
    convention: str
    static_support: tuple[int, ...]
    variable_support: tuple[int, ...]
    responses: tuple
    terms: tuple
    boundaries: tuple


def _mean_model(temporal, start, end):
    """Assemble the aligned, duration-weighted field and source responses."""
    if not start < end:
        raise ValueError("Expected a positive half-open mean interval")
    civil = temporal.convention == "gregorian-julian-year"

    def elapsed(b, a):
        if civil:
            return _civil_elapsed(b, a, convention=temporal.convention)
        # These endpoints have already been resolved to binary64 years.
        # Compute differences before rounding, especially short intervals
        # relative to distant term origins.
        return Fraction(b) - Fraction(a)

    duration = elapsed(end, start)
    if not isfinite(float(duration)):
        raise ValueError("Unrepresentable mean interval")
    boundaries = {start, end}
    for windows in temporal.entries:
        for lo, hi, _, _ in windows:
            if lo is not None:
                boundaries.update(t for t in (lo, hi) if start < t < end)
    boundaries = tuple(sorted(boundaries))

    def rounded(value):
        out = float(value)
        if not isfinite(out) or (value and out == 0):
            raise ValueError("Unrepresentable mean coefficient response")
        return out

    def sinpi(value):
        # Subtract the nearest integer in rational arithmetic to retain
        # exact zeros and small remainders close to multiples of pi.
        nearest = round(value)
        return (-1 if nearest % 2 else 1) * sin(pi * float(value - nearest))

    def factor(kind, a, b, origin, period):
        width = elapsed(b, a)
        if kind == "constant":
            return rounded(width / duration)
        midpoint = (elapsed(a, origin) + elapsed(b, origin)) / 2
        if kind == "linear":
            return rounded(midpoint * width / duration)
        p = Fraction(period)
        cycles = width / p
        if cycles > 2**52:
            raise ValueError("Unrepresentable periodic phase")
        if cycles.denominator == 1:
            return 0.0
        d = float(cycles)
        if d < 2**-52:
            sinc = 1.0  # correction below binary64 resolution
        else:
            sinc = sinpi(cycles) / (pi * d)
        phase = 2 * midpoint / p
        f = sinpi(phase + Fraction(1, 2) if kind == "cosine" else phase)
        return rounded(Fraction(f) * Fraction(sinc) * width / duration)

    cosine, sine, responses, details = [], [], [], []
    static, variable = [], []
    for index, windows in enumerate(temporal.entries):
        spans = []
        for lo, hi, _, _ in windows:
            a, b = (start, end) if lo is None else (max(start, lo), min(end, hi))
            if a < b:
                spans.append((a, b))
        cursor = start
        for a, b in sorted(spans):
            if a != cursor:
                raise ValueError("Incomplete coefficient time coverage")
            cursor = b
        if cursor != end:
            raise ValueError("Incomplete coefficient time coverage")
        (static if windows[0][0] is None else variable).append(index)

        row, c, s = [], [], []
        for lo, hi, base, terms in windows:
            a, b = (start, end) if lo is None else (max(start, lo), min(end, hi))
            active = (a, b) if a < b else None
            # Terms with the same kind and period but distinct identities
            # and origins remain separate. Base is an ordinary constant.
            for label, (kind, amp, origin, period) in (
                (base[0], ("constant", base[1], lo, None)),
                *terms,
            ):
                if active is None:
                    weight = 0.0
                else:
                    # Adjacent segments of this same term integrate as one.
                    # Rounding at unrelated joins can spoil cancellation.
                    weight = factor(kind, a, b, origin, period)
                values = (amp[0] * weight, amp[1] * weight)
                if (
                    not isfinite(weight)
                    or not all(map(isfinite, values))
                    or any(
                        a and weight and v == 0
                        for a, v in zip(amp, values, strict=True)
                    )
                ):
                    raise ValueError("Unrepresentable mean coefficient response")
                c.append(values[0])
                s.append(values[1])
                row.append(
                    _MeanTerm(label, (lo, hi), active, kind, origin, period, weight)
                )
        cosine.append(fsum(c))
        sine.append(fsum(s))
        details.append(tuple(row))
        responses.append(tuple((term.identity, term.weight) for term in row))
    source = replace(
        temporal.source,
        notes=(
            *temporal.source.notes,
            f"Resolved interval mean [{start!s}, {end!s}) ({temporal.convention})",
            "Interval coefficient uncertainties not propagated",
        ),
    )
    result = GravityModel(
        name=temporal.name,
        body=temporal.body,
        frame=temporal.frame,
        gm=temporal.gm,
        radius=temporal.radius,
        tide_system=temporal.tide_system,
        coefficients=Harmonics(cosine, sine),
        source=source,
    )
    return _ResolvedMean(
        result,
        (start, end),
        temporal.convention,
        tuple(static),
        tuple(variable),
        tuple(responses),
        tuple(details),
        boundaries,
    )
