import stat
import struct
from hashlib import sha256
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from pygeoid.io._archive_manifest import _archive_manifest

TARGET = "coefficients/model.gfc"
CURRENT = b"gfc 0 0 1.000000E0 0\r\n"
REPLACEMENT = b"gfc 0 0 2.000000E0 0\n"


def digest(data):
    return sha256(data).hexdigest()


def plan(source, **changes):
    return _archive_manifest(
        source,
        **(
            dict(
                source_sha256=digest(source.read_bytes()),
                member=TARGET,
                content_sha256=digest(CURRENT),
                replacement=REPLACEMENT,
                replacement_sha256=digest(REPLACEMENT),
                source_limit=10000,
                content_limit=1000,
            )
            | changes
        ),
    )


def archive(tmp_path, entries=()):
    path = tmp_path / "inventory.zip"
    with ZipFile(path, "w") as z:
        for name, data in entries:
            z.writestr(name, data)
        z.writestr(TARGET, CURRENT)
    return path


def test_verified_inventory_order_and_unknown_members(tmp_path, monkeypatch):
    path = tmp_path / "source.zip"
    binary = b"\x00\xff\x10unidentified"
    with ZipFile(path, "w") as z:
        z.comment = b"archive comment"
        z.mkdir("coefficients")
        unknown = ZipInfo("raw/unknown.dat", date_time=(2020, 5, 4, 3, 2, 0))
        unknown.comment = b"opaque member comment\x00"
        unknown.compress_type = ZIP_DEFLATED
        unknown.external_attr = (stat.S_IFREG | 0o640) << 16
        z.writestr(unknown, binary)
        z.writestr(TARGET, CURRENT)
        z.writestr("caf\u00e9.txt", b"not a model")
    before = path.read_bytes()
    files_before = tuple(tmp_path.iterdir())

    def forbid(*args, **kwargs):
        raise AssertionError("Inventory must not extract or write an archive")

    for name in ("extract", "extractall", "write", "writestr"):
        monkeypatch.setattr(ZipFile, name, forbid)
    result = plan(path)
    assert result.source_sha256 == digest(before)
    assert result.comment == b"archive comment"
    assert [m.name for m in result.members] == [
        "coefficients/",
        "raw/unknown.dat",
        TARGET,
        "caf\u00e9.txt",
    ]
    directory, member, target, other = result.members
    assert directory.directory and not directory.replace
    assert directory.source_sha256 == digest(b"")
    assert member.comment == unknown.comment
    assert member.date_time == unknown.date_time
    assert member.external_attr == unknown.external_attr
    assert member.compression == ZIP_DEFLATED
    assert member.source_sha256 == member.output_sha256 == digest(binary)
    assert member.source_size == member.output_size == len(binary)
    assert not member.replace
    assert target.replace and target.source_sha256 == digest(CURRENT)
    assert target.output_sha256 == digest(REPLACEMENT)
    assert target.output_size == len(REPLACEMENT)
    assert not other.replace and other.source_sha256 == digest(b"not a model")
    assert path.read_bytes() == before
    assert tuple(tmp_path.iterdir()) == files_before


@pytest.mark.parametrize(
    "entries",
    [
        [("a", b"x"), ("a", b"y")],
        [("A", b"x"), ("a", b"y")],
        [("caf\u00e9", b"x"), ("cafe\u0301", b"y")],
        [("a", b"x"), ("A/child", b"y")],
        [("a/", b""), ("A", b"x")],
        [("../outside", b"x")],
        [("a/../b", b"x")],
        [("/absolute", b"x")],
        [("drive:C", b"x")],
        [("a\\b", b"x")],
        [("a//b", b"x")],
        [("a/CON", b"x")],
        [("a\uff0fb", b"x")],  # compatibility-normalised slash
        [("COEFFICIENTS/MODEL.GFC", b"x")],  # target collision
    ],
)
def test_unsafe_or_colliding_unknown_member(tmp_path, entries):
    if entries[0][0] == "a" and len(entries) == 2 and entries[1][0] == "a":
        with pytest.warns(UserWarning, match="Duplicate"):
            path = archive(tmp_path, entries)
    else:
        path = archive(tmp_path, entries)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        plan(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["symlink", "extra", "bzip2", "local_extra"])
def test_unsupported_metadata_even_on_unknown_member(tmp_path, kind):
    unknown = ZipInfo("unknown.bin")
    if kind == "symlink":
        unknown.create_system = 3
        unknown.external_attr = (stat.S_IFLNK | 0o777) << 16
    elif kind == "extra":
        unknown.extra = struct.pack("<HH2s", 0xCDEF, 2, b"xx")
    elif kind == "bzip2":
        unknown.compress_type = ZIP_BZIP2
    path = archive(tmp_path, [(unknown, b"unknown")])
    if kind == "local_extra":
        raw = bytearray(path.read_bytes())
        # Local-only extra length for the unrelated first member;
        # central metadata remains unchanged.
        raw[28:30] = b"\x01\x00"
        path.write_bytes(raw)
    with pytest.raises(ValueError, match="metadata"):
        plan(path)


def test_hashes_and_budgets(tmp_path):
    path = archive(tmp_path, [("unselected", b"supplement")])
    before = path.read_bytes()
    for changes in (
        dict(source_sha256="a" * 64),
        dict(content_sha256="b" * 64),
        dict(replacement_sha256="c" * 64),
        dict(replacement=bytearray(REPLACEMENT)),
        dict(member="COEFFICIENTS/MODEL.GFC"),
        dict(source_limit=len(before) - 1),
        dict(content_limit=len(CURRENT) + len(b"supplement") - 1),
        dict(
            replacement=b"x" * 100,
            replacement_sha256=digest(b"x" * 100),
            content_limit=100,
        ),
    ):
        with pytest.raises(ValueError):
            plan(path, **changes)
    assert path.read_bytes() == before
    # Inclusive exact total content and source budgets.
    output = plan(
        path, source_limit=len(before), content_limit=len(CURRENT) + len(b"supplement")
    )
    assert output.members[-1].replace


def test_no_trailing_bytes_or_sfx_prefix(tmp_path):
    path = archive(tmp_path)
    original = path.read_bytes()
    for modified in (original + b"tail", b"prefix" + original):
        path.write_bytes(modified)
        with pytest.raises(ValueError, match="framing"):
            plan(path)


def test_verify_unknown_member_crc_not_just_the_selected_pin(tmp_path):
    path = archive(tmp_path, [("other.bin", b"unknown")])
    raw = bytearray(path.read_bytes())
    # Stored bytes begin after the fixed local header and name. Change
    # unrelated content without updating its CRC, then pin the new outer
    # bytes. Selected member is still intact; inventory must still refuse.
    raw[30 + len("other.bin")] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="archive"):
        plan(path)
