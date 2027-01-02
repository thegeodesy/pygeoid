"""Half-open membership intervals of existing temporal coefficient windows."""

from datetime import datetime
from typing import NamedTuple

from ._temporal_model import TemporalGravityModel, _instant


class _ActiveTerm(NamedTuple):
    coefficient: int
    window_index: int
    identity: str
    window: tuple
    kind: str
    origin: datetime | float | None
    period: float | None
    base: bool


class _TemporalArc(NamedTuple):
    start: datetime | float
    end: datetime | float
    terms: tuple[_ActiveTerm, ...]
    missing: tuple[int, ...]

    @property
    def complete(self):
        """Whether every packed coefficient has an active base window."""
        return not self.missing


class _TemporalBreakpoints(NamedTuple):
    interval: tuple
    convention: str
    arcs: tuple[_TemporalArc, ...]


def _temporal_breakpoints(model, start, end, *, convention):
    """List maximal half-open arcs with constant source term membership.

    Parameters
    ----------
    model : TemporalGravityModel
        Validated packed coefficient windows. Each base and all its
        associated terms share their original validity window.
    start, end : float or datetime.datetime
        Strictly increasing request endpoints, in the model's convention.
        Intervals are left-inclusive and right-exclusive.
    convention : str
        Must match the model's explicitly declared convention. Numerical
        years are already caller-resolved. The gregorian-julian-year
        convention uses naive Gregorian instants; no physical time
        scale conversion is performed.

    Returns
    -------
    _TemporalBreakpoints
        The requested interval, convention and chronological arcs
        covering the entire request, including partially or wholly
        uncovered regions. Terms are in packed coefficient and original
        within-window source order (base first). A term identity includes
        its packed index and source window ordinal, so equal labels in
        different windows are never merged. The original window, kind,
        origin and period remain attached; static bases have None
        endpoints and origin. Missing packed coefficient indices are
        explicit and complete indicates whether all are covered.

    Notes
    -----
    Membership does not depend on numerical amplitudes or instantaneous
    temporal factors: explicit zero terms remain members. Static windows
    apply throughout the request. Touching windows change ownership
    exactly at their shared time. Distinct binary64 or civil timestamps
    are never conflated by a midpoint, rounding tolerance or elapsed
    time conversion. No coefficients, uncertainty or interpolation
    across a gap are computed.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from pygeoid.models import ModelSource
    >>> model = TemporalGravityModel(
    ...     degree=0, entries=[(
    ...         (2000, 2001, ("base", (1, 0)), ()),
    ...         (2002, 2003, ("base", (2, 0)), ()))],
    ...     convention="years", name="Synthetic", body="Earth",
    ...     frame=None, tide_system=None, gm=4e14*u.m**3/u.s**2,
    ...     radius=6e6*u.m, source=ModelSource("synthetic", "0"*64))
    >>> result = _temporal_breakpoints(model, 2000, 2003, convention="years")
    >>> [(a.start, a.end, a.missing) for a in result.arcs]
    [(2000.0, 2001.0, ()), (2001.0, 2002.0, (0,)), (2002.0, 2003.0, ())]
    """
    if not isinstance(model, TemporalGravityModel):
        raise TypeError("Expected a temporal gravity model")
    if not isinstance(convention, str) or convention != model.convention:
        raise ValueError("Incompatible year convention")
    civil = convention == "gregorian-julian-year"
    start, end = _instant(start, civil), _instant(end, civil)
    if start >= end:
        raise ValueError("Expected strictly increasing interval endpoints")

    # Map each clipped boundary to coefficient window removals and arrivals.
    # The constructor already validated non-overlap within each coefficient.
    arrivals = {}
    departures = {}
    for coefficient, windows in enumerate(model.entries):
        for window_index, (lo, hi, base, terms) in enumerate(windows):
            a, b = (start, end) if lo is None else (max(start, lo), min(end, hi))
            if a >= b:
                continue
            active = [
                _ActiveTerm(
                    coefficient,
                    window_index,
                    base[0],
                    (lo, hi),
                    "constant",
                    lo,
                    None,
                    True,
                )
            ]
            active.extend(
                _ActiveTerm(
                    coefficient,
                    window_index,
                    identity,
                    (lo, hi),
                    kind,
                    origin,
                    period,
                    False,
                )
                for identity, (kind, _, origin, period) in terms
            )
            arrivals.setdefault(a, []).append((coefficient, tuple(active)))
            departures.setdefault(b, []).append(coefficient)

    # Sweep the union of boundaries, dropping old ownership before adding
    # new ownership at a touching boundary. Each interior event changes
    # at least one source window identity, so all emitted arcs are maximal.
    cuts = sorted({start, end} | arrivals.keys() | departures.keys())
    active = {}
    arcs = []
    indices = range(len(model.entries))
    for a, b in zip(cuts, cuts[1:]):
        for coefficient in departures.get(a, ()):
            del active[coefficient]
        for coefficient, terms in arrivals.get(a, ()):
            active[coefficient] = terms
        arcs.append(
            _TemporalArc(
                a,
                b,
                tuple(term for index in indices for term in active.get(index, ())),
                tuple(index for index in indices if index not in active),
            )
        )
    return _TemporalBreakpoints((start, end), convention, tuple(arcs))
