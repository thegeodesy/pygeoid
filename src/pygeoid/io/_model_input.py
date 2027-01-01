"""Read a static file by content on exactly one selected snapshot."""

from pathlib import Path

from ._coefficient_probe import _resolve_coefficient_format
from ._coefficient_stream import _CONTENT_LIMIT, _SOURCE_LIMIT, _coefficient_stream
from ._icgem import _decode_snapshot


def _model_input(path, *, format, member, frame, zero_degrees):
    path = Path(path)
    with _coefficient_stream(
        path,
        member=member,
        source_limit=_SOURCE_LIMIT,
        content_limit=_CONTENT_LIMIT,
        auto_member=True,
    ) as (stream, source, content, selected):
        _resolve_coefficient_format(stream, byte_limit=1024**2, format_hint=format)
        return _decode_snapshot(
            stream, path, source, content, selected, frame, zero_degrees
        )
