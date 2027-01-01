"""Read only explicitly selected pinned monthly local files."""

from dataclasses import replace
from pathlib import Path

from ._icgem import _decode
from ._monthly_selection import _monthly_selection
from ._verified_coefficients import _verified_coefficients


def _monthly_replay(
    records, files, *, frame, zero_degrees, source_limit, content_limit, **selection
):
    """files maps selected immutable records to (Dataset, path, member)."""
    out = []
    for month, record in _monthly_selection(records, **selection):
        if record is None:
            out.append((month, None))
            continue
        if record not in files:
            raise ValueError("Missing pinned dataset")
        d, path, member = files[record]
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
            model = _decode(stream, Path(path), source, selected, frame, zero_degrees)
            if selected is not None:
                model = replace(
                    model,
                    source=replace(
                        model.source,
                        notes=(
                            *model.source.notes,
                            f"Selected content SHA-256 {content}",
                        ),
                    ),
                )
        out.append((month, (record, d, model)))
    return tuple(out)
