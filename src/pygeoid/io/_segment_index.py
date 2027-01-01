"""Index all ICGEM 2.0 base validity windows."""

from ._icgem import _ERRORS
from ._icgem_dates import _decode_date
from ._segmented_tokens import _segment_groups
from ._validity_windows import _validity_windows


def _segment_index(records, *, errors, max_degree):
    """Group all terms by coefficient and ordered half-open interval."""
    groups, bases = _segment_groups(records, errors=errors, max_degree=max_degree)
    if not bases:
        raise ValueError("Missing temporal bases")
    # Validate overlaps once. No single-epoch selection is needed.
    windows = _validity_windows(bases, bases[0][1])
    names = _ERRORS[errors]
    width = 5 + 2 * len(names)
    for (*_, lo, hi), terms in groups.items():
        for (kind, period), term in terms.items():
            raw = term["raw"]
            values = term["values"]
            term.update(
                window=(_decode_date(lo), _decode_date(hi)),
                origin=_decode_date(lo),
                errors={
                    name: values[2 + 2 * i : 4 + 2 * i] for i, name in enumerate(names)
                },
                raw_period=raw[width + 2] if period is not None else None,
                comments=raw[width + 2 + (period is not None) :],
            )
    return {
        key: tuple((span, groups[(*key, *span)]) for span in spans)
        for key, (spans, _) in windows.items()
    }
