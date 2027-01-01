"""Replay verified selected bytes without coefficient interpretation."""

from hashlib import sha256
from pathlib import Path

from ._coefficient_stream import _coefficient_stream
from ._model_output import _publish_output, _write_model_output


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
    exact_archive=False,
    source_limit,
    content_limit,
):
    """Copy pinned content or, with exact_archive, the complete original ZIP.

    Exact archive replay verifies both the source and the named member,
    then preserves every byte including unselected files and ZIP metadata.
    No output member or text format may be specified in this mode.
    """
    a, b = Path(source), Path(destination)
    if a.resolve() == b.resolve() or (b.exists() and a.samefile(b)):
        raise ValueError("Replay requires a different destination")
    if exact_archive and (
        b.suffix.lower() != ".zip" or format is not None or member is not None
    ):
        raise ValueError("Exact archive replay requires a ZIP destination only")
    with _coefficient_stream(
        a,
        member=source_member,
        source_limit=source_limit,
        content_limit=content_limit,
        exact_archive=exact_archive,
    ) as (stream, raw, content, selected):
        if raw != source_sha256 or content != content_sha256:
            raise ValueError("Pinned replay digest mismatch")

        def produce(out):
            digest = sha256()
            while chunk := stream.read(65536):
                if out.write(chunk) != len(chunk):
                    raise OSError("Short coefficient replay write")
                digest.update(chunk)
            if digest.hexdigest() != (raw if exact_archive else content):
                raise ValueError("Replay stream digest mismatch")

        if exact_archive:
            _publish_output(b, produce, replace=overwrite)
        else:
            _write_model_output(
                b, produce, format=format, member=member, replace=overwrite
            )
    return raw, content, selected
