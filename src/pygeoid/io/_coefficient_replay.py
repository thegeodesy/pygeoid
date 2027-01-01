"""Replay verified selected bytes without coefficient interpretation."""

from pathlib import Path

from ._coefficient_stream import _coefficient_stream
from ._model_output import _write_model_output


def _coefficient_replay(
    source,
    destination,
    *,
    source_sha256,
    content_sha256,
    source_member=None,
    member=None,
    format=None,
    overwrite=False,
    source_limit,
    content_limit,
):
    """Copy exactly the pinned selected content, not the original ZIP bytes."""
    a, b = Path(source), Path(destination)
    if a.resolve() == b.resolve() or (b.exists() and a.samefile(b)):
        raise ValueError("Replay requires a different destination")
    with _coefficient_stream(
        a, member=source_member, source_limit=source_limit, content_limit=content_limit
    ) as (stream, raw, content, selected):
        if raw != source_sha256 or content != content_sha256:
            raise ValueError("Pinned replay digest mismatch")

        def produce(out):
            while chunk := stream.read(65536):
                out.write(chunk)

        _write_model_output(b, produce, format=format, member=member, replace=overwrite)
    return raw, content, selected
