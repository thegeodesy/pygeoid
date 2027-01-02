"""Public monthly selection of immutable, explicitly pinned catalogue metadata."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from ._catalogue import Dataset, VerifiedDataset
from ._coefficient_stream import _CONTENT_LIMIT, _SOURCE_LIMIT
from ._monthly_coverage import _month_index, _monthly_coverage, _MonthlyRecord
from ._monthly_selection import _monthly_selection
from ._series_manifest import (
    _select_series,
    _series_manifest,
    _SeriesPin,
    _SeriesSelection,
)


def _catalogue_rows(catalogue, *, centre, release, first, last):
    """Convert explicit declarations to the existing monthly record profile."""
    records = []
    descriptors = {}
    start, stop = _month_index(first), _month_index(last)
    for entry in catalogue:
        required = {"centre", "release", "month", "start", "end", "epoch", "dataset"}
        if (
            not isinstance(entry, Mapping)
            or required - entry.keys()
            or entry.keys() - required - {"member", "digest"}
        ):
            raise ValueError("Expected an explicit monthly catalogue declaration")
        if (entry["centre"], entry["release"]) != (centre, release):
            continue
        month = tuple(entry["month"])
        if not start <= _month_index(month) <= stop:
            continue
        dataset = entry["dataset"]
        if not isinstance(dataset, Dataset):
            raise TypeError("Expected a pinned Dataset")
        file = dataset.file
        row = _MonthlyRecord(
            centre,
            release,
            month,
            file.edition,
            entry["start"],
            entry["end"],
            entry["epoch"],
            PurePosixPath(file.filename).name,
            file.sha256,
        )
        member = entry.get("member")
        digest = entry.get("digest", file.sha256 if member is None else None)
        descriptor = dataset, member, digest
        # Validate even unselected candidate metadata without opening files.
        _monthly_selection(
            (row,), centre=centre, release=release, first=month, last=month, pins={}
        )
        _series_manifest(
            (row,),
            {row: descriptor},
            centre=centre,
            release=release,
            first=month,
            last=month,
            pins={month: row.edition},
        )
        if row in descriptors and descriptors[row] != descriptor:
            raise ValueError("Conflicting monthly descriptor for one record")
        records.append(row)
        descriptors[row] = descriptor
    return tuple(records), descriptors


def _validate_selection(selection):
    """Reconcile pinned descriptors and the complete inclusive calendar."""
    records = []
    descriptors = {}
    pins = {}
    for month, pin, coverage in selection.months:
        records.extend(coverage)
        if pin is not None:
            if not isinstance(pin, _SeriesPin):
                raise ValueError("Invalid saved monthly pin")
            pins[month] = pin
            descriptors[pin.record] = (pin.dataset, pin.member, pin.digest)
    # Revalidate even a directly constructed selection. Comparing to the
    # original also rejects misplaced, missing, duplicate or reordered
    # month entries rather than silently reconstructing the selection.
    rebuilt = _select_series(
        records,
        descriptors,
        centre=selection.centre,
        release=selection.release,
        first=selection.first,
        last=selection.last,
        pins=pins,
    )
    if (
        rebuilt.months != selection.months
        or rebuilt.first != selection.first
        or rebuilt.last != selection.last
    ):
        raise ValueError("Invalid saved monthly coverage")
    return descriptors


@dataclass(frozen=True, slots=True)
class MonthlyModelSelection(_SeriesSelection):
    """Select a declared inclusive month range without downloading models.

    Attributes
    ----------
    centre, release : str
        Exact processing centre and release.
    first, last : tuple of int
        Inclusive (year, month) bounds.
    months : tuple
        Ordered (month, pin or None, candidate records) triples. The immutable
        selected pin exposes record, dataset, member, digest and source.
        Records contain edition, actual start, end, epoch, filename and
        SHA-256. All matching candidate records, including duplicates, remain
        visible irrespective of the chosen edition.

    Notes
    -----
    Use :meth:`from_catalogue` with explicit dates, epochs and editions.
    A month with no record is missing. A represented month without a pin
    is unresolved. Neither case contributes a zero or interpolated value.
    Coverage uses [start, end) and unambiguous civil datetime labels, without
    joining or converting different time scales.
    """

    def __post_init__(self):
        _validate_selection(self)

    @classmethod
    def from_catalogue(cls, catalogue, *, centre, release, first, last, pins=None):
        """Resolve exact selected editions in a synthetic or saved catalogue.

        Parameters
        ----------
        catalogue : iterable of mappings
            Each mapping supplies centre, release, month (year, month),
            start, end, epoch (civil datetime), and :class:`Dataset`.
            Optional member is an exact archive member and digest its
            SHA-256 (required for members, otherwise the original SHA-256).
            The Dataset supplies original filename, edition and digest.
        centre, release : str
            Exact, case-sensitive labels.
        first, last : tuple of int
            Inclusive month range, in increasing order.
        pins : mapping, optional
            Month to exact edition string, or a previously returned pin for
            stronger record, Dataset and member identity checking. A unique
            candidate is selected automatically; duplicate or competing rows
            require a pin and remain unresolved otherwise. A pin cannot
            select a missing, conflicting or out-of-range record.

        Returns
        -------
        MonthlyModelSelection
            Deterministic immutable records, including gaps and alternatives.
            No coefficient file is opened and no network request is made.

        Raises
        ------
        ValueError
            For invalid month bounds, ambiguous edition metadata or stale
            or incompatible pins and file descriptors.

        Examples
        --------
        >>> from pygeoid.io import MonthlyModelSelection
        >>> s = MonthlyModelSelection.from_catalogue(
        ...     [], centre="C", release="R", first=(2024, 12), last=(2025, 1))
        >>> s.missing_months
        ((2024, 12), (2025, 1))
        """
        first, last = tuple(first), tuple(last)
        # Check range and labels even when the catalogue is empty.
        _monthly_coverage((), centre=centre, release=release, first=first, last=last)
        if pins is None:
            pins = {}
        if not isinstance(pins, Mapping):
            raise ValueError("Expected explicit monthly edition pins")
        requested = dict(pins)
        for month in requested:
            _month_index(month)
        records, descriptors = _catalogue_rows(
            catalogue, centre=centre, release=release, first=first, last=last
        )
        coverage = _monthly_coverage(
            records, centre=centre, release=release, first=first, last=last
        )
        chosen = {}
        for group in coverage:
            if group.month in requested:
                pin = requested.pop(group.month)
                if isinstance(pin, _SeriesPin):
                    chosen[group.month] = pin
                    continue
                if not isinstance(pin, str) or not pin.strip():
                    raise ValueError("Invalid edition pin")
                matches = set(r for r in group.records if r.edition == pin)
                if len(matches) != 1:
                    raise ValueError("Stale or conflicting monthly edition pin")
                row = matches.pop()
                source = "explicit edition pin"
            elif len(group.records) == 1:
                row = group.records[0]
                source = "unique catalogue record"
            else:
                continue
            chosen[group.month] = _SeriesPin(row, *descriptors[row], source)
        if requested:
            raise ValueError("Pin outside monthly coverage")
        selected = _select_series(
            records,
            descriptors,
            centre=centre,
            release=release,
            first=first,
            last=last,
            pins=chosen,
        )
        return cls(centre, release, first, last, selected.months)

    @property
    def missing_months(self):
        """Return months without a matching catalogue declaration."""
        return tuple(month for month, _, candidates in self.months if not candidates)

    @property
    def unresolved_months(self):
        """Return represented months that do not have a selected pin."""
        return tuple(month for month, pin, rows in self.months if rows and pin is None)

    @property
    def duplicate_months(self):
        """Return months with repeated identical source declarations."""
        return tuple(
            month for month, _, rows in self.months if len(rows) > len(set(rows))
        )

    @property
    def competing_months(self):
        """Return months with distinct competing source declarations."""
        return tuple(month for month, _, rows in self.months if len(set(rows)) > 1)

    def verify_local(self, paths):
        """Verify selected original files, explicitly supplied by month.

        Parameters
        ----------
        paths : mapping
            Month to existing local original file, one per selected pin and
            no extra paths. The approved Dataset verifier checks size and
            SHA-256. Original names need not be preserved on relocation.

        Returns
        -------
        tuple
            (month, VerifiedDataset or None) pairs in selection order.
            Unresolved and missing months have None. No model is decoded,
            no archive member is opened, and no missing file is downloaded.
            Member digest validation is reserved for subsequent replay.
        """
        selected = {month for month, pin, _ in self.months if pin is not None}
        if not isinstance(paths, Mapping) or set(paths) != selected:
            raise ValueError("Expected a local path for each selected month only")
        for month in paths:
            _month_index(month)
        return tuple(
            (
                month,
                None
                if pin is None
                else VerifiedDataset(
                    pin.dataset, pin.dataset.verify_local(paths[month])
                ),
            )
            for month, pin, _ in self.months
        )

    def open(
        self,
        paths,
        *,
        frame=None,
        zero_degrees=(),
        source_limit=_SOURCE_LIMIT,
        content_limit=_CONTENT_LIMIT,
    ):
        """Open the saved monthly selection from verified local originals.

        Parameters
        ----------
        paths : mapping
            Month to existing local original file, exactly one per selected
            pin. Directories may change on relocation; retain each pinned
            file basename. Supply no path for an unresolved or missing month.
        frame : str, optional
            Caller-supplied body-fixed frame realisation.
        zero_degrees : iterable of int, optional
            Entirely absent positive degrees permitted as declared zero.
            By default require complete static coefficient support.
        source_limit, content_limit : int, optional
            Positive byte limits for each original and its selected content,
            respectively. Both default to 2 GiB.

        Returns
        -------
        tuple
            Named result with the original selection and months: ordered
            (month, replay or None, coverage records) triples. Each replay
            is (pinned record, Dataset, GravityModel). No arithmetic or
            missing-month replacement is performed.

        Raises
        ------
        ValueError
            If paths, metadata, original bytes, selected archive member or
            coefficient contents do not match the pinned declarations.
        FileNotFoundError
            If a selected original is absent.

        Notes
        -----
        Use the saved pins, not the current default catalogue. Files and
        selected archive members are verified on bounded snapshots before
        decoding. Return only after every selected original has been
        successfully reopened; a failed transfer must be resolved by the
        caller before retrying. No downloads or cache repair occur.

        Examples
        --------
        >>> from pygeoid.io import MonthlyModelSelection
        >>> selection = MonthlyModelSelection.from_catalogue(
        ...     [], centre="C", release="R", first=(2024, 12), last=(2025, 1))
        >>> selection.open({}).months
        (((2024, 12), None, ()), ((2025, 1), None, ()))
        """
        from ._relocated_series import _relocated_series

        selected = {
            month: pin.record for month, pin, _ in self.months if pin is not None
        }
        if not isinstance(paths, Mapping) or set(paths) != set(selected):
            raise ValueError("Expected a local path for each selected month only")
        for month in paths:
            _month_index(month)
        return _relocated_series(
            self,
            {record: paths[month] for month, record in selected.items()},
            frame=frame,
            zero_degrees=zero_degrees,
            source_limit=source_limit,
            content_limit=content_limit,
        )
