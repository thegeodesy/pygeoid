"""Verify a complete relocated monthly pin set before any model decoding."""

from os.path import normcase
from pathlib import Path
from typing import NamedTuple

from ._monthly_catalogue import _validate_selection
from ._relocated_series import _relocated_series
from ._series_manifest import _SeriesSelection
from ._verified_coefficients import _verified_coefficients


class _VerifiedSeriesPinSet(NamedTuple):
    selection: _SeriesSelection
    root: Path
    months: tuple


def _series_pin_set(selection, root, *, source_limit, content_limit):
    """Verify all selected file and member identities under a relocated root.

    Parameters
    ----------
    selection : MonthlyModelSelection or _SeriesSelection
        Saved immutable monthly pins, including original catalogue relative
        filenames and exact selected-member identities.
    root : path-like
        New local root of the original relative catalogue layout.
    source_limit, content_limit : int
        Positive separate byte budgets for each enclosing and selected
        content snapshot, respectively.

    Returns
    -------
    _VerifiedSeriesPinSet
        Original selection, absolute root and ordered (month, pin, path,
        coverage) records. Undecided or missing months retain None for
        both pin and path. No model is decoded.

    Notes
    -----
    Conflicting enclosing identities assigned to one target path are
    rejected before opening files. Different explicitly pinned members in
    a shared original archive are permitted. The existing catalogue path
    verifier refuses links in managed filenames, and the selected snapshot
    verifier rechecks both enclosing and member digests. No file is
    downloaded, copied into the root, altered or inferred from another
    month. Verification is point-in-time evidence, not a file lock.

    Examples
    --------
    >>> from pygeoid.io import MonthlyModelSelection
    >>> from tempfile import TemporaryDirectory
    >>> selection = MonthlyModelSelection.from_catalogue(
    ...     [], centre="C", release="R", first=(2024, 12), last=(2025, 1))
    >>> with TemporaryDirectory() as root:
    ...     result = _series_pin_set(selection, root, source_limit=1000,
    ...                              content_limit=1000)
    >>> result.months
    (((2024, 12), None, None, ()), ((2025, 1), None, None, ()))
    """
    if not isinstance(selection, _SeriesSelection):
        raise TypeError("Expected saved series selection")
    if any(type(v) is not int or v <= 0 for v in (source_limit, content_limit)):
        raise ValueError("Expected positive integer size budgets")
    _validate_selection(selection)
    root = Path(root).resolve()
    targets = {}
    for _, pin, _ in selection.months:
        if pin is None:
            continue
        file = pin.dataset.file
        key = normcase(str(root / file.filename))
        identity = file.sha256, file.size
        if key in targets and targets[key] != identity:
            raise ValueError("Conflicting original hashes or sizes at a target path")
        targets[key] = identity
        if file.size > source_limit:
            raise ValueError("Pinned size exceeds source budget")

    verified = []
    for month, pin, coverage in selection.months:
        path = None
        if pin is not None:
            path = pin.dataset.file.verify(root)
            with _verified_coefficients(
                pin.dataset,
                path,
                member=pin.member,
                source_limit=source_limit,
                content_limit=content_limit,
            ) as (_, source, content, member):
                if (source, content, member) != (
                    pin.record.sha256,
                    pin.digest,
                    pin.member,
                ):
                    raise ValueError("Selected member disagrees with monthly pin set")
        verified.append((month, pin, path, coverage))
    return _VerifiedSeriesPinSet(selection, root, tuple(verified))


def _replay_series_pin_set(
    selection, root, *, frame, zero_degrees, source_limit, content_limit
):
    """Preflight the entire relocated pin set, then eagerly reopen solutions.

    Recheck all pins during existing eager replay, so a changed file after
    preflight cannot produce a partially returned series. No snapshots or
    models are held by preflight, and no earlier-month decode can occur
    before the preflight succeeds.
    """
    checked = _series_pin_set(
        selection, root, source_limit=source_limit, content_limit=content_limit
    )
    return _relocated_series(
        checked.selection,
        {pin.record: path for _, pin, path, _ in checked.months if pin is not None},
        frame=frame,
        zero_degrees=zero_degrees,
        source_limit=source_limit,
        content_limit=content_limit,
    )
