"""Verified, bounded snapshots of local coefficient files."""

import os
import stat
from contextlib import contextmanager
from hashlib import sha256
from io import BufferedReader
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import BadZipFile, ZipFile, is_zipfile

_CHUNK = 65536
_SOURCE_LIMIT = 2 * 1024**3
_CONTENT_LIMIT = 2 * 1024**3
_METADATA_LIMIT = 8 * 1024**2


class _BoundedZipReader(BufferedReader):
    """Cap ZIP directory reads independently of the source byte budget."""

    def __init__(self, raw, limit):
        super().__init__(raw)
        self.limit = limit

    def read(self, size=-1):
        if size < 0:
            position = self.tell()
            self.seek(0, os.SEEK_END)
            size = self.tell() - position
            self.seek(position)
        if size > self.limit:
            raise ValueError("ZIP metadata read budget exceeded")
        return super().read(size)


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _copy(source, destination, limit):
    digest = sha256()
    size = 0
    while chunk := source.read(min(_CHUNK, limit - size + 1)):
        size += len(chunk)
        if size > limit:
            raise ValueError("Coefficient size budget exceeded")
        digest.update(chunk)
        destination.write(chunk)
    destination.seek(0)
    return digest.hexdigest(), size


@contextmanager
def _coefficient_stream(
    path,
    *,
    member=None,
    source_limit,
    content_limit,
    metadata_limit=8 * 1024 * 1024,
    auto_member=False,
    exact_archive=False,
):
    """Yield (stream, source digest, content digest, member name).

    Copy the regular local file into a private temporary snapshot, then
    select exactly one non-directory ZIP member if requested. Disk usage
    is bounded by the sum of the budgets, and copy buffers by 64 KiB.
    The stream is seekable and closed on context exit. Digests describe
    the snapshot, not a subsequent read of the original path. For exact
    archive replay, the stream contains the original ZIP after the selected
    member has been verified. Read it in chunks within the metadata budget.
    """
    if type(exact_archive) is not bool or (exact_archive and member is None):
        raise ValueError("Exact archive replay requires a named member")
    if any(type(v) is not int or v <= 0 for v in (source_limit, content_limit)):
        raise ValueError("Expected positive integer size budgets")
    if type(metadata_limit) is not int or metadata_limit < 65557:
        raise ValueError("ZIP metadata budget must be at least 65557 bytes")
    path = Path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular local file")
    with TemporaryFile("w+b") as snapshot:
        with path.open("rb") as raw:
            before = os.fstat(raw.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > source_limit:
                raise ValueError("Invalid source or source size budget exceeded")
            source_digest, size = _copy(raw, snapshot, source_limit)
            if (
                size != before.st_size
                or _identity(before) != _identity(os.fstat(raw.fileno()))
                or _identity(before) != _identity(path.stat())
            ):
                raise ValueError("Coefficient source changed during read")
        archive = is_zipfile(snapshot)
        snapshot.seek(0)
        if not archive:
            # A truncated ZIP signature must not silently be treated as plain.
            signature = snapshot.read(4)
            snapshot.seek(0)
            if signature in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
                raise ValueError("Invalid ZIP container")
            if member is not None:
                raise ValueError("Member selection requires a ZIP archive")
            if size > content_limit:
                raise ValueError("Coefficient content size budget exceeded")
            with BufferedReader(snapshot) as selected:
                yield selected, source_digest, source_digest, None
            return
        with _BoundedZipReader(snapshot, metadata_limit) as archive_stream:
            try:
                container = ZipFile(archive_stream)
            except BadZipFile as exc:
                raise ValueError("Invalid ZIP container") from exc
            with container:
                if auto_member and member is None:
                    files = [item for item in container.infolist() if not item.is_dir()]
                    if len(files) != 1:
                        raise ValueError("Select one unique non-directory ZIP member")
                    member = files[0].filename
                matches = [
                    item for item in container.infolist() if item.filename == member
                ]
                if (
                    len(matches) != 1
                    or matches[0].is_dir()
                    or matches[0].orig_filename != member
                ):
                    raise ValueError("Select one unique non-directory ZIP member")
                info = matches[0]
                if info.file_size > content_limit:
                    raise ValueError("Coefficient content size budget exceeded")
                with TemporaryFile("w+b") as content:
                    try:
                        with container.open(info) as selected:
                            content_digest, count = _copy(
                                selected, content, content_limit
                            )
                    except (BadZipFile, EOFError) as exc:
                        raise ValueError("Invalid or truncated ZIP member") from exc
                    if count != info.file_size:
                        raise ValueError("Truncated ZIP member")
                    if exact_archive:
                        archive_stream.seek(0)
                        yield archive_stream, source_digest, content_digest, member
                    else:
                        with BufferedReader(content) as selected:
                            yield selected, source_digest, content_digest, member
