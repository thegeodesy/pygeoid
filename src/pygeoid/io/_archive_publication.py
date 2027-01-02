"""Publish one verified member edit without changing the source archive."""

import struct
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from zlib import compressobj, crc32

from ._archive_identity import _ArchiveIdentity, _check_paths
from ._archive_manifest import _archive_manifest, _ArchivePlan
from ._coefficient_stream import _METADATA_LIMIT, _coefficient_stream
from ._model_output import _publish_output


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated archive layout")
    return data


def _write(stream, data):
    if stream.write(data) != len(data):
        raise OSError("Short archive write")


def _zip32(*values):
    if any(not 0 <= value < 0xFFFFFFFF for value in values):
        raise ValueError("Unsupported ZIP64 output layout")


def _encode(source, stage, container, replacement, target):
    """Copy ordinary ZIP records literally, adjusting only sizes and offsets."""
    central = []
    source.seek(container.start_dir)
    for info in container.infolist():
        header = bytearray(_read(source, 46))
        name_size, extra_size, comment_size = struct.unpack_from("<3H", header, 28)
        if header[:4] != b"PK\x01\x02" or extra_size:
            raise ValueError("Unsupported central archive layout")
        name = _read(source, name_size)
        comment = _read(source, comment_size)
        central.append((header, name, comment))
    footer = bytearray(_read(source, 22))
    comment = _read(source, len(container.comment))
    if footer[:4] != b"PK\x05\x06" or comment != container.comment or source.read(1):
        raise ValueError("Unsupported central archive layout")

    # Local and central metadata were independently verified by the manifest.
    # Check record boundaries and exact raw filename spellings as well.
    source.seek(0)
    for info, (header, name, _) in zip(container.infolist(), central, strict=True):
        if source.tell() != info.header_offset:
            raise ValueError("Unsupported gap or overlapping archive records")
        local = bytearray(_read(source, 30))
        name_size, extra_size = struct.unpack_from("<2H", local, 26)
        if extra_size or _read(source, name_size) != name:
            raise ValueError("Unsupported local archive filename layout")
        offset = stage.tell()
        _zip32(offset)
        struct.pack_into("<L", header, 42, offset)
        if info.filename == target:
            source.seek(info.compress_size, 1)
            if info.compress_type == ZIP_DEFLATED:
                # Preserve the original deflate option bits and select a
                # corresponding level; the exact compressed bytes may differ.
                level = {0: 6, 2: 9, 4: 3, 6: 1}[info.flag_bits & 6]
                compressor = compressobj(level, wbits=-15)
                data = compressor.compress(replacement) + compressor.flush()
            else:
                data = replacement
            _zip32(len(data), len(replacement))
            sizes = (crc32(replacement), len(data), len(replacement))
            struct.pack_into("<3L", local, 14, *sizes)
            struct.pack_into("<3L", header, 16, *sizes)
            _write(stage, local)
            _write(stage, name)
            _write(stage, data)
        else:
            _write(stage, local)
            _write(stage, name)
            remaining = info.compress_size
            while remaining:
                data = _read(source, min(65536, remaining))
                _write(stage, data)
                remaining -= len(data)
    if source.tell() != container.start_dir:
        raise ValueError("Unsupported gap before archive directory")
    start = stage.tell()
    for header, name, comment in central:
        for part in (header, name, comment):
            _write(stage, part)
    length = stage.tell() - start
    _zip32(start, length, stage.tell())
    struct.pack_into("<2L", footer, 12, length, start)
    _write(stage, footer)
    _write(stage, container.comment)


def _archive_publication(
    source,
    destination,
    *,
    plan,
    replacement,
    source_limit,
    content_limit,
    metadata_limit=_METADATA_LIMIT,
    overwrite=False,
):
    """Write a private archive plan, then return the verified output identity.

    The plan is not an authorization to skip verification. At use, regenerate
    the full inventory from the pinned source and compare it to the plan;
    encode from another bounded snapshot checked against the same source pin.
    Preserve all sibling local bytes and supported member/container metadata.
    The edited member is recompressed if needed. Reopen the staged ZIP and
    verify its full inventory, including all sibling and edited-member hashes,
    before allowing atomic publication. No extraction or input mutation.
    Source and destination must be distinct; no-clobber is the default.

    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     source = Path(directory) / "source.zip"
    ...     destination = Path(directory) / "output.zip"
    ...     with ZipFile(source, "w") as archive:
    ...         archive.writestr("model.gfc", b"old")
    ...         archive.writestr("note", b"keep")
    ...     budgets = dict(source_limit=1000, content_limit=1000)
    ...     plan = _archive_manifest(source, member="model.gfc",
    ...         source_sha256=sha256(source.read_bytes()).hexdigest(),
    ...         content_sha256=sha256(b"old").hexdigest(),
    ...         replacement=b"new", replacement_sha256=sha256(b"new").hexdigest(),
    ...         **budgets)
    ...     identity = _archive_publication(source, destination, plan=plan,
    ...         replacement=b"new", **budgets)
    ...     with ZipFile(destination) as archive:
    ...         assert archive.read("model.gfc") == b"new"
    ...         assert archive.read("note") == b"keep"
    >>> identity.member
    'model.gfc'
    """
    a, b = Path(source), Path(destination)
    if a.resolve() == b.resolve() or (b.exists() and a.samefile(b)):
        raise ValueError("Archive edit requires a different destination")
    if not isinstance(plan, _ArchivePlan):
        raise ValueError("Expected a verified archive plan")
    targets = [item for item in plan.members if item.replace]
    if len(targets) != 1 or targets[0].directory:
        raise ValueError("Expected one regular replacement member")
    target = targets[0]
    budgets = dict(content_limit=content_limit, metadata_limit=metadata_limit)
    pins = dict(
        member=target.name,
        replacement=replacement,
        replacement_sha256=target.output_sha256,
        **budgets,
    )
    fresh = _archive_manifest(
        a,
        source_sha256=plan.source_sha256,
        source_limit=source_limit,
        content_sha256=target.source_sha256,
        **pins,
    )
    if fresh != plan:
        raise ValueError("Changed archive replacement plan")

    identity = None

    def produce(stage):
        nonlocal identity
        with _coefficient_stream(
            a,
            member=target.name,
            source_limit=source_limit,
            exact_archive=True,
            **budgets,
        ) as (stream, raw, content, selected):
            if (raw, content, selected) != (
                plan.source_sha256,
                target.source_sha256,
                target.name,
            ):
                raise ValueError("Changed archive source at publication")
            with ZipFile(stream) as container:
                _check_paths(container)
                _encode(stream, stage, container, replacement, target.name)
        stage.flush()
        stage.seek(0)
        digest = sha256()
        count = 0
        while chunk := stage.read(65536):
            digest.update(chunk)
            count += len(chunk)
        output_hash = digest.hexdigest()
        # Verify staged bytes through the independent inventory reader. The
        # output may be larger than the source budget, e.g. a longer edit;
        # the actual staged size is bounded by the source plus replacement.
        published = _archive_manifest(
            stage.name,
            source_sha256=output_hash,
            source_limit=count,
            content_sha256=target.output_sha256,
            **pins,
        )
        expected = tuple(
            item._replace(
                source_sha256=item.output_sha256,
                source_size=item.output_size,
                source_crc32=crc32(replacement) if item.replace else item.source_crc32,
            )
            for item in plan.members
        )
        if published.comment != plan.comment or published.members != expected:
            raise ValueError("Staged archive inventory differs from replacement plan")
        identity = _ArchiveIdentity(output_hash, target.output_sha256, target.name)

    _publish_output(b, produce, replace=overwrite)
    return identity
