import stat
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io._archive_identity import _archive_identity
from pygeoid.models import GlobalGravityModel

MEMBER = "models/small.gfc"
DATA = b"gfc 0 0 1 0\n"


def digest(data):
    return sha256(data).hexdigest()


def verify(path, **overrides):
    return _archive_identity(
        path,
        **(
            dict(
                member=MEMBER,
                source_sha256=digest(path.read_bytes()),
                content_sha256=digest(DATA),
                source_limit=2000,
                content_limit=1000,
            )
            | overrides
        ),
    )


def make_archive(path, entries=(), *, data=DATA):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(MEMBER, data)
        for name, payload in entries:
            archive.writestr(name, payload)
    return path


def test_reopen_published_canonical_model(tmp_path, monkeypatch):
    model = GlobalGravityModel(
        name="Synthetic",
        body="Earth",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        tide_system=None,
        coefficients=Harmonics([1], [0]),
    )
    archive = tmp_path / "model.zip"
    model.to_file(archive, member=MEMBER)
    before = archive.read_bytes()
    with ZipFile(archive) as z:
        data = z.read(MEMBER)
    expected = digest(before), digest(data), MEMBER

    def forbid(*args, **kwargs):
        raise AssertionError("Must not extract or write")

    for name in ("extract", "extractall", "write", "writestr"):
        monkeypatch.setattr(ZipFile, name, forbid)
    pins = verify(
        archive,
        source_sha256=expected[0],
        content_sha256=expected[1],
        source_limit=len(before),
        content_limit=len(data),
    )
    assert pins == expected
    assert pins.source_sha256 != pins.content_sha256
    assert archive.read_bytes() == before
    assert tuple(tmp_path.iterdir()) == (archive,)
    with pytest.raises(AttributeError):
        pins.member = "other"
    other = tmp_path / "renamed"
    archive.rename(other)
    assert (
        _archive_identity(
            other,
            **pins._asdict(),
            source_limit=len(before),
            content_limit=len(data),
        )
        == pins
    )
    assert GlobalGravityModel.from_file(
        other, member=MEMBER
    ).coefficients.cosine.tolist() == [1.0]


def test_independent_pins_and_budgets(tmp_path):
    path = make_archive(tmp_path / "model.zip")
    baseline = verify(path)
    # Change enclosing metadata without changing selected bytes.
    with ZipFile(path, "a") as archive:
        archive.comment = b"different container"
    with pytest.raises(ValueError, match="Stale archive"):
        verify(path, **baseline._asdict())
    updated = verify(path)
    assert updated.source_sha256 != baseline.source_sha256
    assert updated.content_sha256 == baseline.content_sha256

    # Pin the new valid ZIP but keep the old selected-member digest.
    make_archive(path, data=b"gfc 0 0 2 0\n")
    with pytest.raises(ValueError, match="Changed member"):
        verify(path)
    for overrides in (
        dict(member="missing.gfc"),
        dict(member="MODELS/SMALL.GFC"),
        dict(source_sha256="a" * 64),
        dict(content_sha256="A" * 64),
        dict(source_limit=1),
        dict(content_limit=1),
        dict(metadata_limit=1),
    ):
        with pytest.raises(ValueError):
            verify(path, **(dict(content_sha256=digest(b"gfc 0 0 2 0\n")) | overrides))


@pytest.mark.parametrize(
    "entries",
    [
        [(MEMBER, DATA)],
        [("other", b"a"), ("other", b"b")],
        [("Models/Small.gfc", b"alias")],
        [("Models/other.gfc", b"aliased parent")],
        [("caf\u00e9", b"a"), ("cafe\u0301", b"b")],
        [("models", b"file/directory collision")],
        [("models/small.gfc/", b"dir")],
        [("../outside", b"a")],
        [("a\\b", b"a")],
        [("a//b", b"a")],
        [("a/../b", b"a")],
        [("/absolute", b"a")],
        [("a/CON", b"a")],
        [("a\uff0fb", b"a")],
    ],
)
def test_aliases_and_unsafe_members(tmp_path, entries):
    path = tmp_path / "unsafe.zip"
    if entries[0][0] == MEMBER or entries[0][0] == "other":
        with pytest.warns(UserWarning, match="Duplicate"):
            make_archive(path, entries)
    else:
        make_archive(path, entries)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        verify(path)
    assert path.read_bytes() == before


def test_symlink_and_valid_directories(tmp_path):
    path = make_archive(
        tmp_path / "model.zip",
        [("models/", b""), ("models/other.gfc", b"not selected")],
    )
    assert verify(path).member == MEMBER

    link = ZipInfo("models/alias")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(path, "a") as archive:
        archive.writestr(link, b"small.gfc")
    with pytest.raises(ValueError, match="path type"):
        verify(path)


def test_corrupt_member_and_plain_file(tmp_path):
    path = tmp_path / "model.zip"
    path.write_bytes(DATA)
    with pytest.raises(ValueError):
        verify(path)
    # Corrupt the selected member but update outer pin; CRC fails during
    # decompression before the helper can return any identity.
    with ZipFile(path, "w") as archive:
        archive.writestr(MEMBER, DATA)
    raw = bytearray(path.read_bytes())
    raw[30 + len(MEMBER)] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        verify(path)
