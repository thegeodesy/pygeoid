"""Index all ICGEM 2.0 base validity windows."""

from ._segmented_tokens import _segment_groups
from ._validity_windows import _validity_windows


def _segment_index(records, *, errors, max_degree):
    """Group all terms by coefficient and ordered half-open interval."""
    groups, bases = _segment_groups(records, errors=errors, max_degree=max_degree)
    if not bases:
        raise ValueError("Missing temporal bases")
    # Validate overlaps once. No single-epoch selection is needed.
    windows = _validity_windows(bases, bases[0][1])
    return {
        key: tuple((span, groups[(*key, *span)]) for span in spans)
        for key, (spans, _) in windows.items()
    }
