"""Read only explicitly selected pinned monthly local files."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from ._icgem import _decode
from ._monthly_selection import _monthly_selection
from ._series_manifest import _series_manifest
from ._verified_coefficients import _verified_coefficients


def _replay_month(
    record,
    d,
    path,
    member,
    *,
    frame,
    zero_degrees,
    source_limit,
    content_limit,
    expected_content=None,
):
    if (
        d.file.sha256 != record.sha256
        or d.file.edition != record.edition
        or Path(d.file.filename).name != record.filename
        or Path(path).name != record.filename
    ):
        raise ValueError("Dataset disagrees with monthly pin")
    with _verified_coefficients(
        d,
        path,
        member=member,
        source_limit=source_limit,
        content_limit=content_limit,
    ) as (stream, source, content, selected):
        if expected_content is not None and (
            selected != member or content != expected_content
        ):
            raise ValueError("Selected member disagrees with monthly manifest")
        model = _decode(stream, Path(path), source, selected, frame, zero_degrees)
        if selected is not None:
            model = replace(
                model,
                source=replace(
                    model.source,
                    notes=(*model.source.notes, f"Selected content SHA-256 {content}"),
                ),
            )
    return record, d, model


def _monthly_replay(
    records, files, *, frame, zero_degrees, source_limit, content_limit, **selection
):
    """files maps selected immutable records to (Dataset, path, member)."""
    zero_degrees = tuple(zero_degrees)
    out = []
    for month, record in _monthly_selection(records, **selection):
        if record is None:
            out.append((month, None))
            continue
        if record not in files:
            raise ValueError("Missing pinned dataset")
        d, path, member = files[record]
        out.append(
            (
                month,
                _replay_month(
                    record,
                    d,
                    path,
                    member,
                    frame=frame,
                    zero_degrees=zero_degrees,
                    source_limit=source_limit,
                    content_limit=content_limit,
                ),
            )
        )
    return tuple(out)


def _monthly_manifest_replay(
    records,
    descriptors,
    paths,
    *,
    frame,
    zero_degrees,
    source_limit,
    content_limit,
    **selection,
):
    """Yield verified months in manifest order without retaining decoded models.

    The supplied path mapping is keyed by the selected immutable monthly
    records. Descriptors pin both enclosing file and selected content
    identities as in _series_manifest. A single centre, release and edition
    is required for the selected series. Each result is (month, replay,
    coverage records), where replay is None for gaps or a (record, Dataset,
    model) triple. The selected record retains actual start, end and epoch;
    coverage records include competing and duplicate declarations. No
    start/end dates or missing coefficients are inferred from month labels.

    Manifest metadata is checked before opening any local file. Each model
    is decoded from a bounded, independently verified snapshot and yielded
    only after its snapshot has closed. Failures stop subsequent iteration;
    they do not imply already yielded months were invalid.
    """
    if not isinstance(paths, Mapping):
        raise ValueError("Expected explicit local path mapping")
    if any(type(v) is not int or v <= 0 for v in (source_limit, content_limit)):
        raise ValueError("Expected positive integer size budgets")
    zero_degrees = tuple(zero_degrees)
    manifest = _series_manifest(records, descriptors, **selection)
    selected = [item for _, item, _ in manifest if item is not None]
    if len({item[0].edition for item in selected}) > 1:
        raise ValueError("Mixed monthly editions")
    if any(item[0] not in paths for item in selected):
        raise ValueError("Missing pinned local path")
    for month, item, coverage in manifest:
        if item is None:
            yield month, None, coverage
        else:
            record, dataset, member, digest = item
            yield (
                month,
                _replay_month(
                    record,
                    dataset,
                    paths[record],
                    member,
                    frame=frame,
                    zero_degrees=zero_degrees,
                    source_limit=source_limit,
                    content_limit=content_limit,
                    expected_content=digest,
                ),
                coverage,
            )
