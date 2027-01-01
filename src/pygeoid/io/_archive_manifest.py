"""Read-only inventory and replacement planning for a verified ZIP."""

import stat
import struct
import unicodedata
from datetime import datetime
from hashlib import sha256
from typing import NamedTuple
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as ZlibError

from ._coefficient_stream import _coefficient_stream
from ._model_destination import _invalid_component


class _MemberPlan(NamedTuple):
    name: str
    directory: bool
    source_sha256: str
    source_size: int
    source_crc32: int
    compression: int
    date_time: tuple
    create_system: int
    create_version: int
    extract_version: int
    flags: int
    internal_attr: int
    external_attr: int
    comment: bytes
    output_sha256: str
    output_size: int
    replace: bool


class _ArchivePlan(NamedTuple):
    source_sha256: str
    comment: bytes
    members: tuple[_MemberPlan, ...]


def _digest(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("Expected an explicit lowercase SHA-256 pin")
    return value


def _name_key(name, directory):
    """A conservative cross-platform path identity, not an output rename."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Unsafe archive member name")
    text = name[:-1] if directory and name.endswith("/") else name
    parts = text.split("/")
    key = tuple(unicodedata.normalize("NFKC", p).casefold() for p in parts)
    for p in (*parts, *key):
        if (
            _invalid_component(p)
            or "/" in p
            or "\\" in p
            or any(unicodedata.category(c) in ("Cc", "Cf", "Cs") for c in p)
        ):
            raise ValueError("Unsafe archive member path")
    return key


def _footer(stream, container, infos):
    """Refuse nonstandard archive framing and multi-disk/ZIP64 containers."""
    stream.seek(0, 2)
    size = stream.tell()
    length = min(size, 65557)
    stream.seek(size - length)
    tail = stream.read(length)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0 or len(tail) - i < 22:
        raise ValueError("Unsupported ZIP footer")
    _, disk, start_disk, count, total, cd_size, offset, comment = struct.unpack(
        "<4s4H2LH", tail[i : i + 22]
    )
    offsets = [info.header_offset for info in infos]
    if (
        disk
        or start_disk
        or count != total
        or total != len(infos)
        or total == 65535
        or 0xFFFFFFFF in (cd_size, offset)
        or offset + cd_size != size - length + i
        or i + 22 + comment != len(tail)
        or tail[i + 22 :] != container.comment
        or (offsets and offsets[0] != 0)
        or offsets != sorted(set(offsets))
    ):
        raise ValueError("Unsupported archive framing or disk metadata")


def _metadata(stream, info):
    """Only ordinary files/directories and explicitly supported ZIP metadata."""
    if info.orig_filename != info.filename:
        raise ValueError("Ambiguous archive filename")
    try:
        dt = datetime(*info.date_time)
    except ValueError as exc:
        raise ValueError("Unsupported archive timestamp metadata") from exc
    mode = stat.S_IFMT(info.external_attr >> 16)
    directory = info.is_dir()
    allowed_flags = 0x800 | (6 if info.compress_type == ZIP_DEFLATED else 0)
    if (
        info.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
        or info.flag_bits & ~allowed_flags
        or info.create_system not in (0, 3)
        or info.extract_version > 20
        or info.internal_attr not in (0, 1)
        or info.volume
        or info.reserved
        or info.extra
        or mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG)
        or info.external_attr & 8
        or (info.external_attr & 16 and not directory)
        or (directory and (info.file_size or info.CRC))
    ):
        raise ValueError("Unsupported archive member metadata")
    # The central directory alone does not disclose local extra fields.
    # Refuse unsupported local extensions and inconsistent local metadata.
    stream.seek(info.header_offset)
    raw = stream.read(30)
    if len(raw) != 30:
        raise ValueError("Invalid local archive header")
    magic, version, flags, method, mtime, mdate, crc, compressed, size, _, extra = (
        struct.unpack("<4s5H3L2H", raw)
    )
    if (
        magic != b"PK\x03\x04"
        or version != info.extract_version
        or flags != info.flag_bits
        or method != info.compress_type
        or mtime != (dt.hour << 11 | dt.minute << 5 | dt.second // 2)
        or mdate != ((dt.year - 1980) << 9 | dt.month << 5 | dt.day)
        or crc != info.CRC
        or compressed != info.compress_size
        or size != info.file_size
        or extra
    ):
        raise ValueError("Unsupported or inconsistent local archive metadata")


def _member_digest(container, info):
    digest = sha256()
    count = 0
    with container.open(info) as stream:
        while chunk := stream.read(min(65536, info.file_size - count + 1)):
            count += len(chunk)
            if count > info.file_size:
                raise ValueError("Archive member exceeds declared size")
            digest.update(chunk)
    if count != info.file_size:
        raise ValueError("Truncated archive member")
    return digest.hexdigest()


def _archive_manifest(
    source,
    *,
    source_sha256,
    member,
    content_sha256,
    replacement,
    replacement_sha256,
    source_limit,
    content_limit,
    metadata_limit=8 * 1024**2,
):
    """Plan one literal regular-file member replacement, without publication.

    Verify exact enclosing ZIP, selected member and supplied replacement
    bytes against the caller's SHA-256 pins. The existing private bounded
    snapshot prevents path replacement during the inventory. Inventory all
    original member names, order, decompressed hashes, sizes, CRC and
    supported metadata, preserving exact literal spellings and comments.
    No member is extracted to a path; no input or output archive is edited.

    The content budget covers the sum of decompressed original or projected
    output sizes, not just the selected file. Names may not alias under
    conservative Unicode compatibility normalisation and case folding.
    Reject unsafe paths, file/directory collisions and unsupported ZIP
    metadata instead of promising that a future writer can preserve them.
    The returned immutable plan identifies both source and output content;
    a later writer must independently verify these pins at its own use.
    """
    source_sha256, content_sha256, replacement_sha256 = map(
        _digest, (source_sha256, content_sha256, replacement_sha256)
    )
    _name_key(member, False)
    if (
        type(replacement) is not bytes
        or type(content_limit) is not int
        or content_limit <= 0
        or len(replacement) > content_limit
        or sha256(replacement).hexdigest() != replacement_sha256
    ):
        raise ValueError("Invalid or stale replacement bytes")
    try:
        with _coefficient_stream(
            source,
            member=member,
            source_limit=source_limit,
            content_limit=content_limit,
            metadata_limit=metadata_limit,
            exact_archive=True,
        ) as (stream, raw, selected, name):
            if raw != source_sha256 or selected != content_sha256 or name != member:
                raise ValueError("Stale archive or member hash")
            with ZipFile(stream) as container:
                infos = container.infolist()
                _footer(stream, container, infos)
                keys = {}
                total = 0
                for info in infos:
                    _metadata(stream, info)
                    key = _name_key(info.filename, info.is_dir())
                    if key in keys:
                        raise ValueError("Duplicate normalised archive path")
                    keys[key] = info.is_dir()
                    total += info.file_size
                    if total > content_limit:
                        raise ValueError("Archive content budget exceeded")
                for key in keys:
                    if any(keys.get(key[:i]) is False for i in range(1, len(key))):
                        raise ValueError("Archive file/directory collision")
                target = container.getinfo(member)
                if total - target.file_size + len(replacement) > content_limit:
                    raise ValueError("Projected archive content budget exceeded")
                plan = []
                for info in infos:
                    digest = _member_digest(container, info)
                    edit = info.filename == member
                    if edit and digest != content_sha256:
                        raise ValueError("Stale selected member hash")
                    plan.append(
                        _MemberPlan(
                            info.filename,
                            info.is_dir(),
                            digest,
                            info.file_size,
                            info.CRC,
                            info.compress_type,
                            info.date_time,
                            info.create_system,
                            info.create_version,
                            info.extract_version,
                            info.flag_bits,
                            info.internal_attr,
                            info.external_attr,
                            info.comment,
                            replacement_sha256 if edit else digest,
                            len(replacement) if edit else info.file_size,
                            edit,
                        )
                    )
                return _ArchivePlan(raw, container.comment, tuple(plan))
    except (BadZipFile, EOFError, RuntimeError, NotImplementedError, ZlibError) as exc:
        raise ValueError("Invalid or unsupported archive") from exc
