"""Verify the independent enclosing and selected-member identities of a ZIP."""

import stat
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from ._archive_manifest import _digest, _name_key
from ._coefficient_stream import _METADATA_LIMIT, _coefficient_stream


class _ArchiveIdentity(NamedTuple):
    source_sha256: str
    content_sha256: str
    member: str


def _check_paths(container):
    # Intern path components rather than storing every full path prefix.
    # Deeply nested untrusted names then require linear space.
    edges = {}
    parents = set()
    entries = {}
    for info in container.infolist():
        if info.orig_filename != info.filename:
            raise ValueError("Ambiguous archive filename")
        directory = info.is_dir()
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG):
            raise ValueError("Unsupported archive member path type")
        name = info.filename.removesuffix("/") if directory else info.filename
        key = _name_key(info.filename, directory)
        node = 0
        for part, normalised in zip(name.split("/"), key, strict=True):
            if entries.get(node) is False:
                raise ValueError("Archive file/directory collision")
            parents.add(node)
            node, spelling = edges.setdefault(
                (node, normalised), (len(edges) + 1, part)
            )
            if spelling != part:
                raise ValueError("Aliased archive path spelling")
        if node in entries:
            raise ValueError("Duplicate or aliased archive member")
        if not directory and node in parents:
            raise ValueError("Archive file/directory collision")
        entries[node] = directory


def _archive_identity(
    path,
    *,
    member,
    source_sha256,
    content_sha256,
    source_limit,
    content_limit,
    metadata_limit=_METADATA_LIMIT,
):
    """Verify one published local ZIP and its explicitly named member.

    Parameters
    ----------
    path : path-like
        Local archive path (not necessarily with a ZIP suffix).
    member : str
        Exact literal name of a regular file member, not a directory.
    source_sha256, content_sha256 : str
        Independent expected lowercase SHA-256 digests of the complete
        archive and selected uncompressed bytes, respectively.
    source_limit, content_limit : int
        Positive maximum byte counts for the archive and selected member.
    metadata_limit : int, optional
        Maximum ZIP metadata read in bytes, at least 65557. Default 8 MiB.

    Returns
    -------
    _ArchiveIdentity
        Immutable verified pins and member name, reusable at a relocated
        path with the same explicit byte budgets.

    Raises
    ------
    ValueError
        For incompatible pins, unsafe or ambiguous member paths,
        unsupported ZIP content or exceeded budgets.

    Notes
    -----
    Hash the complete archive and independently decompress and hash the
    selected member from that same private snapshot. Check the entire
    central directory for duplicate and conservatively normalised path
    aliases. No files are extracted or written. Unselected contents are
    covered by the enclosing digest, not separately decompressed. This
    verifies byte identity, not scientific validity.

    Examples
    --------
    >>> from hashlib import sha256
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from zipfile import ZipFile
    >>> data = b"gfc 0 0 1 0"
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "model.zip"
    ...     with ZipFile(path, "w") as archive:
    ...         archive.writestr("model.gfc", data)
    ...     pins = _archive_identity(path, member="model.gfc",
    ...         source_sha256=sha256(path.read_bytes()).hexdigest(),
    ...         content_sha256=sha256(data).hexdigest(),
    ...         source_limit=1000, content_limit=1000)
    ...     assert _archive_identity(path, **pins._asdict(),
    ...         source_limit=1000, content_limit=1000) == pins
    >>> pins.member
    'model.gfc'
    """
    _digest(source_sha256)
    _digest(content_sha256)
    _name_key(member, False)
    try:
        with _coefficient_stream(
            path,
            member=member,
            source_limit=source_limit,
            content_limit=content_limit,
            metadata_limit=metadata_limit,
            exact_archive=True,
        ) as (stream, source, content, selected):
            if source != source_sha256:
                raise ValueError("Stale archive SHA-256 identity")
            if content != content_sha256 or selected != member:
                raise ValueError("Changed member identity or SHA-256")
            with ZipFile(stream) as container:
                _check_paths(container)
            return _ArchiveIdentity(source, content, selected)
    except (BadZipFile, EOFError, RuntimeError, NotImplementedError, ZlibError) as exc:
        raise ValueError("Invalid or unsupported ZIP archive") from exc
