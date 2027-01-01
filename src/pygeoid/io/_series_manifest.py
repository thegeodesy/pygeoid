"""Ordered offline manifest binding monthly coverage to a pinned member."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from ._catalogue import Dataset
from ._model_destination import _invalid_component
from ._monthly_coverage import _month_index, _monthly_coverage, _MonthlyRecord
from ._monthly_selection import _monthly_selection


def _series_manifest(records, descriptors, *, centre, release, first, last, pins):
    """Bind selected records to (Dataset, member, member digest) declarations."""
    records = tuple(records)
    coverage = _monthly_coverage(
        records, centre=centre, release=release, first=first, last=last
    )
    selected = _monthly_selection(
        records, centre=centre, release=release, first=first, last=last, pins=pins
    )
    seen = set()
    contents = set()
    result = []
    for (month, record), group in zip(selected, coverage, strict=True):
        if record is None:
            result.append((month, None, group.records))
            continue
        try:
            dataset, member, digest = descriptors[record]
        except KeyError as exc:
            raise ValueError("Missing pinned file declaration") from exc
        if (
            not isinstance(dataset, Dataset)
            or dataset.file.edition != record.edition
            or dataset.file.sha256 != record.sha256
            or PurePosixPath(dataset.file.filename).name != record.filename
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(x not in "0123456789abcdef" for x in digest)
            or (member is None and digest != record.sha256)
            or (
                member is not None
                and (
                    not isinstance(member, str)
                    or "\\" in member
                    or any(_invalid_component(part) for part in member.split("/"))
                )
            )
        ):
            raise ValueError("Conflicting file identity")
        alias = (dataset.file.id, member)
        if alias in seen:
            raise ValueError("Monthly alias collision")
        seen.add(alias)
        identity = (dataset.file.sha256, member)
        if identity in contents:
            raise ValueError("Monthly content alias collision")
        contents.add(identity)
        result.append((month, (record, dataset, member, digest), group.records))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class _SeriesPin:
    """One exact manifest identity and the caller's pin provenance."""

    record: _MonthlyRecord
    dataset: Dataset
    member: str | None
    digest: str
    source: str


@dataclass(frozen=True, slots=True)
class _SeriesSelection:
    """Ordered immutable series evidence; a None pin is undecided."""

    centre: str
    release: str
    first: tuple[int, int]
    last: tuple[int, int]
    months: tuple[
        tuple[tuple[int, int], _SeriesPin | None, tuple[_MonthlyRecord, ...]], ...
    ]


def _select_series(records, descriptors, *, centre, release, first, last, pins):
    """Select exact monthly manifest identities, never choosing implicitly.

    Pins map declared year-month pairs to _SeriesPin instances including
    complete scientific coverage, the exact Dataset and member identity,
    and an explicit source of the pin. A month without a pin is undecided,
    whether missing, singly represented or competing. All candidate records
    are retained in sorted coverage order. No files are opened or decoded.

    A changed release, edition, date window, Dataset or member declaration
    cannot silently satisfy a previous pin. Reusing a selected member alias
    for multiple months is rejected even if its catalogue ID was changed.
    """
    if not isinstance(pins, Mapping):
        raise ValueError("Expected exact monthly pins")
    first, last = tuple(first), tuple(last)
    pins = dict(pins)
    expected = pins.copy()
    for month, pin in pins.items():
        _month_index(month)
        if (
            not isinstance(pin, _SeriesPin)
            or not isinstance(pin.record, _MonthlyRecord)
            or pin.record.month != month
            or pin.record.centre != centre
            or pin.record.release != release
            or not isinstance(pin.source, str)
            or not pin.source.strip()
        ):
            raise ValueError("Invalid or stale monthly pin")

    records = tuple(records)
    if any(not isinstance(r, _MonthlyRecord) for r in records):
        raise TypeError("Expected monthly records")
    coverage = _monthly_coverage(
        records, centre=centre, release=release, first=first, last=last
    )
    chosen = []
    for group in coverage:
        # Validate every candidate as a monthly record, without supposing
        # that its extent or epoch follows from its nominal month.
        editions = {}
        for record in group.records:
            _monthly_selection(
                (record,),
                centre=centre,
                release=release,
                first=group.month,
                last=group.month,
                pins={},
            )
            if record.edition in editions and editions[record.edition] != record:
                raise ValueError("Conflicting monthly edition metadata or hashes")
            editions[record.edition] = record
        pin = pins.pop(group.month, None)
        if pin is not None:
            if pin.record not in group.records:
                raise ValueError("Stale monthly pin coverage or edition")
            chosen.append(pin.record)
        # Preserve gaps and unresolved competing declarations alike.
    if pins:
        raise ValueError("Pin outside monthly coverage")

    # Use the existing manifest validator for the chosen records only.
    # Unchosen records remain in coverage, without manufacturing file pins.
    selected = _series_manifest(
        chosen,
        descriptors,
        centre=centre,
        release=release,
        first=first,
        last=last,
        pins={r.month: r.edition for r in chosen},
    )
    months = []
    for group, (_, entry, _) in zip(coverage, selected, strict=True):
        pin = None
        if entry is not None:
            # Match the complete original pin, including member and Dataset.
            pin = expected[group.month]
            if (pin.record, pin.dataset, pin.member, pin.digest) != entry:
                raise ValueError("Stale member or dataset identity")
        months.append((group.month, pin, group.records))
    return _SeriesSelection(centre, release, tuple(first), tuple(last), tuple(months))
