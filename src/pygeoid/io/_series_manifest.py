"""Ordered offline manifest binding monthly coverage to a pinned member."""

from pathlib import PurePosixPath

from ._catalogue import Dataset
from ._model_destination import _invalid_component
from ._monthly_coverage import _monthly_coverage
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
        result.append((month, (record, dataset, member, digest), group.records))
    return tuple(result)
