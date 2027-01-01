"""Eager offline verification of a saved monthly series selection."""

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from ._monthly_catalogue import _validate_selection
from ._monthly_replay import _replay_month
from ._series_manifest import _SeriesSelection


class _RelocatedSeries(NamedTuple):
    selection: _SeriesSelection
    months: tuple


def _relocated_series(
    selection, paths, *, frame, zero_degrees, source_limit, content_limit
):
    """Replay all saved pins before returning any usable monthly series.

    Supply a MonthlyModelSelection or its private series representation
    and a local path mapping keyed by
    the exact selected monthly records. Directory relocation is supported;
    the pinned file basename, enclosing digest and chosen member digest
    must match. No path is opened for an undecided month. Competing and
    duplicate declarations, revision choices, actual coverage/epochs and
    pin provenance stay with the saved selection.

    The result contains the selection and ordered (month, replay, coverage)
    tuples, where replay is None for an unpinned month or the existing
    (record, Dataset, model) replay triple. Unlike lazy individual replay,
    this is an eager all-or-error result: every selected local snapshot
    is verified and decoded before a series is returned. No acquisition,
    cache repair, implicit edition selection or low-degree substitution.
    """
    if not isinstance(selection, _SeriesSelection):
        raise TypeError("Expected saved series selection")
    if not isinstance(paths, Mapping):
        raise ValueError("Expected exact local path mapping")
    if any(type(v) is not int or v <= 0 for v in (source_limit, content_limit)):
        raise ValueError("Expected positive integer size budgets")
    zero_degrees = tuple(zero_degrees)
    paths = {record: Path(path) for record, path in paths.items()}
    descriptors = _validate_selection(selection)
    if set(paths) != set(descriptors):
        raise ValueError("Supply paths for exactly the selected monthly records")
    if any(paths[r].name != r.filename for r in descriptors):
        raise ValueError("Relocated basename disagrees with monthly pin")

    result = []
    for month, pin, coverage in selection.months:
        replay = None
        if pin is not None:
            replay = _replay_month(
                pin.record,
                pin.dataset,
                paths[pin.record],
                pin.member,
                frame=frame,
                zero_degrees=zero_degrees,
                source_limit=source_limit,
                content_limit=content_limit,
                expected_content=pin.digest,
            )
        result.append((month, replay, coverage))
    return _RelocatedSeries(selection, tuple(result))
