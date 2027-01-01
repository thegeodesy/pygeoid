"""Offline decoding of an explicitly listed and verified edition."""

from pathlib import Path

from ._icgem import _decode_snapshot
from ._listed_model import _listed_model
from ._verified_coefficients import _verified_coefficients


def _catalogue_model(
    html, path, *, frame, zero_degrees, source_limit, content_limit, **selection
):
    listed = _listed_model(html, **selection)
    with _verified_coefficients(
        listed.dataset,
        path,
        member=listed.member,
        source_limit=source_limit,
        content_limit=content_limit,
    ) as (stream, source, content, member):
        model = _decode_snapshot(
            stream, Path(path), source, content, member, frame, zero_degrees
        )
    return listed, model
