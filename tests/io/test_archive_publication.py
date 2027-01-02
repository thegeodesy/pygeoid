"""Private ZIP publication: independent bytes, metadata and failure checks."""

import os
import stat
import struct
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import pytest

from pygeoid.io import _archive_publication as publication
from pygeoid.io._archive_manifest import _archive_manifest

TARGET = "models/test.gfc"
ORIGINAL = b"old\r\n"
REPLACEMENT = b"new\n" * 500
SIBLING = bytes(range(256)) * 310
BUDGETS = dict(source_limit=1000000, content_limit=1000000)


def digest(data):
    return sha256(data).hexdigest()


def make_plan(source, replacement=REPLACEMENT, **budgets):
    return _archive_manifest(
        source,
        member=TARGET,
        source_sha256=digest(source.read_bytes()),
        content_sha256=digest(ORIGINAL),
        replacement=replacement,
        replacement_sha256=digest(replacement),
        **(BUDGETS | budgets),
    )


def publish(source, destination, plan, replacement=REPLACEMENT, **kwargs):
    return publication._archive_publication(
        source,
        destination,
        plan=plan,
        replacement=replacement,
        **(BUDGETS | kwargs),
    )


def create(tmp_path, compression=ZIP_DEFLATED):
    source = tmp_path / "original.zip"
    with ZipFile(source, "w") as z:
        z.comment = b"container comment\x00"
        z.mkdir("models")
        for name, data, method in (
            ("private.bin", SIBLING, ZIP_STORED),
            (TARGET, ORIGINAL, compression),
            ("caf\u00e9.txt", b"\xff\x00", ZIP_DEFLATED),
        ):
            info = ZipInfo(name, (2023, 10, 5, 4, 3, 2))
            info.comment = b"member\x00" + name.encode("utf8")
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o640) << 16
            info.internal_attr = 1
            info.compress_type = method
            z.writestr(info, data)
    return source


def metadata(info):
    return (
        info.filename,
        info.date_time,
        info.create_system,
        info.create_version,
        info.extract_version,
        info.flag_bits,
        info.internal_attr,
        info.external_attr,
        info.comment,
        info.compress_type,
        info.extra,
    )


@pytest.mark.parametrize("compression", [ZIP_STORED, ZIP_DEFLATED])
@pytest.mark.parametrize("replacement", [b"", REPLACEMENT])
def test_verified_zip_publication(tmp_path, compression, replacement):
    source = create(tmp_path, compression)
    destination = tmp_path / "out.zip"
    before = source.read_bytes()
    result = publish(source, destination, make_plan(source, replacement), replacement)
    assert result.source_sha256 == digest(destination.read_bytes())
    assert result.content_sha256 == digest(replacement)
    assert result.member == TARGET
    assert source.read_bytes() == before
    with ZipFile(source) as original, ZipFile(destination) as output:
        assert output.comment == original.comment
        assert output.namelist() == ["models/", "private.bin", TARGET, "caf\u00e9.txt"]
        assert [metadata(i) for i in original.infolist()] == [
            metadata(i) for i in output.infolist()
        ]
        assert output.testzip() is None
        for name, content in (
            ("models/", b""),
            ("private.bin", SIBLING),
            (TARGET, replacement),
            ("caf\u00e9.txt", b"\xff\x00"),
        ):
            assert output.read(name) == content
            if name != TARGET:
                left, right = original.getinfo(name), output.getinfo(name)
                # Compare local header/name/compressed payload independently.
                n = 30 + len(name.encode("utf8")) + left.compress_size
                assert left.compress_size == right.compress_size
                assert (
                    before[left.header_offset : left.header_offset + n]
                    == (
                        destination.read_bytes()[
                            right.header_offset : right.header_offset + n
                        ]
                    )
                )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["original.zip", "out.zip"]


def test_exclusive_and_replacing_publication(tmp_path):
    source = create(tmp_path)
    before = source.read_bytes()
    destination = tmp_path / "out.zip"
    destination.write_bytes(b"previous")
    plan = make_plan(source)
    with pytest.raises(FileExistsError):
        publish(source, destination, plan)
    assert destination.read_bytes() == b"previous"
    publish(source, destination, plan, overwrite=True)
    assert source.read_bytes() == before
    assert not list(tmp_path.glob(".model-*"))
    for alias in (source, tmp_path / "hard.zip", tmp_path / "symbolic.zip"):
        if alias.name == "hard.zip":
            alias.hardlink_to(source)
        elif alias.name == "symbolic.zip":
            alias.symlink_to(source)
        with pytest.raises(ValueError, match="different destination"):
            publish(source, alias, plan, overwrite=True)
        assert source.read_bytes() == before


def test_stale_inputs_and_tampered_plan(tmp_path):
    source = create(tmp_path)
    destination = tmp_path / "out.zip"
    destination.write_bytes(b"previous")
    plan = make_plan(source)
    for bad, replacement in (
        (plan, b"not the intended edit"),
        (plan._replace(comment=b"wrong"), REPLACEMENT),
        (
            plan._replace(
                members=tuple(
                    item._replace(source_sha256="0" * 64)
                    if item.name == "private.bin"
                    else item
                    for item in plan.members
                )
            ),
            REPLACEMENT,
        ),
    ):
        with pytest.raises(ValueError):
            publish(source, destination, bad, replacement, overwrite=True)
        assert destination.read_bytes() == b"previous"
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        publish(source, destination, plan, overwrite=True)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".model-*"))


def test_recheck_source_during_publication(tmp_path, monkeypatch):
    source = create(tmp_path)
    destination = tmp_path / "out.zip"
    plan = make_plan(source)
    real = publication._publish_output

    def change_source(path, producer, *, replace):
        source.write_bytes(source.read_bytes() + b"changed")
        return real(path, producer, replace=replace)

    monkeypatch.setattr(publication, "_publish_output", change_source)
    with pytest.raises(ValueError):
        publish(source, destination, plan)
    assert not destination.exists()
    assert not list(tmp_path.glob(".model-*"))


@pytest.mark.parametrize("overwrite", [False, True])
def test_corrupt_staged_sibling_cannot_commit(tmp_path, monkeypatch, overwrite):
    source = create(tmp_path)
    before = source.read_bytes()
    destination = tmp_path / "out.zip"
    if overwrite:
        destination.write_bytes(b"previous")
    real = publication._encode

    def corrupt(stream, stage, archive, replacement, target):
        real(stream, stage, archive, replacement, target)
        with ZipFile(stage) as z:
            offset = z.getinfo("private.bin").header_offset + 30 + len("private.bin")
        stage.seek(offset)
        stage.write(b"X")  # Original first byte is zero; selected member untouched.

    monkeypatch.setattr(publication, "_encode", corrupt)
    with pytest.raises(ValueError):
        publish(source, destination, make_plan(source), overwrite=overwrite)
    if overwrite:
        assert destination.read_bytes() == b"previous"
    else:
        assert not destination.exists()
    assert source.read_bytes() == before
    assert not list(tmp_path.glob(".model-*"))


def test_concurrent_destination_no_clobber(tmp_path, monkeypatch):
    source = create(tmp_path)
    destination = tmp_path / "out.zip"
    real = os.link

    def compete(stage, path):
        destination.write_bytes(b"competitor")
        return real(stage, path)

    monkeypatch.setattr(os, "link", compete)
    with pytest.raises(FileExistsError):
        publish(source, destination, make_plan(source))
    assert destination.read_bytes() == b"competitor"
    assert not list(tmp_path.glob(".model-*"))


def test_parent_path_alias_is_rejected(tmp_path):
    source = tmp_path / "source.zip"
    with ZipFile(source, "w") as z:
        z.writestr(TARGET, ORIGINAL)
        z.writestr("MODELS/sibling", b"sibling")
    plan = make_plan(source)  # Inventory accepts distinct complete path keys.
    destination = tmp_path / "out.zip"
    with pytest.raises(ValueError, match="Aliased"):
        publish(source, destination, plan)
    assert not destination.exists()
    assert not list(tmp_path.glob(".model-*"))


def test_gap_layout_not_silently_discarded(tmp_path):
    source = create(tmp_path)
    raw = bytearray(source.read_bytes())
    footer = raw.rfind(b"PK\x05\x06")
    offset = struct.unpack_from("<L", raw, footer + 16)[0]
    raw[offset:offset] = b"unsupported padding"
    struct.pack_into("<L", raw, footer + 19 + 16, offset + 19)
    source.write_bytes(raw)
    destination = tmp_path / "out.zip"
    with pytest.raises(ValueError, match="gap"):
        publish(source, destination, make_plan(source))
    assert not destination.exists()
    assert not list(tmp_path.glob(".model-*"))


def test_literal_cp437_name_and_deflate_flags_preserved(tmp_path):
    source = tmp_path / "source.zip"
    with ZipFile(source, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("cafe.txt", b"sibling")
        z.writestr(TARGET, ORIGINAL)
    with ZipFile(source) as z:
        sibling, target = z.infolist()
        central = z.start_dir

    raw = bytearray(source.read_bytes())
    # CP437 e-acute is 0x82; UTF-8 flag remains clear. Set the target's
    # supported deflate option bits in local and central headers.
    raw[sibling.header_offset + 30 + 3] = 0x82
    raw[central + 46 + 3] = 0x82
    second = central + 46 + len("cafe.txt")
    struct.pack_into("<H", raw, target.header_offset + 6, 2)
    struct.pack_into("<H", raw, second + 8, 2)
    struct.pack_into("<L", raw, second + 38, 0)
    source.write_bytes(raw)
    destination = tmp_path / "out.zip"
    publish(source, destination, make_plan(source))
    with ZipFile(destination) as z:
        assert z.namelist() == ["caf\u00e9.txt", TARGET]
        assert z.getinfo("caf\u00e9.txt").flag_bits == 0
        assert z.read("caf\u00e9.txt") == b"sibling"
        assert z.getinfo(TARGET).flag_bits == 2
        assert z.getinfo(TARGET).external_attr == 0
        assert z.read(TARGET) == REPLACEMENT


def test_source_and_content_budget_boundaries(tmp_path):
    source = create(tmp_path, ZIP_STORED)
    source_size = source.stat().st_size
    output_size = len(SIBLING) + 2 + len(REPLACEMENT)
    plan = make_plan(source, source_limit=source_size, content_limit=output_size)
    destination = tmp_path / "out.zip"
    for budgets in (
        dict(source_limit=source_size - 1, content_limit=output_size),
        dict(source_limit=source_size, content_limit=output_size - 1),
    ):
        with pytest.raises(ValueError):
            publish(source, destination, plan, **budgets)
        assert not destination.exists()
    publish(
        source,
        destination,
        plan,
        source_limit=source_size,
        content_limit=output_size,
    )
    assert destination.stat().st_size > source_size


def test_partial_write_does_not_publish(tmp_path, monkeypatch):
    source = create(tmp_path)
    destination = tmp_path / "out.zip"
    destination.write_bytes(b"previous")
    plan = make_plan(source)
    real = publication._write
    calls = 0

    def fail(stage, data):
        nonlocal calls
        calls += 1
        if calls == 5:
            stage.write(data[:1])
            raise OSError("synthetic partial archive write")
        return real(stage, data)

    monkeypatch.setattr(publication, "_write", fail)
    with pytest.raises(OSError, match="partial archive"):
        publish(source, destination, plan, overwrite=True)
    assert destination.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".model-*"))
