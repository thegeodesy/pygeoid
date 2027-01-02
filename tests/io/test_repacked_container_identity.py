"""Repackaging changes the outer identity even if selected data is identical."""

from dataclasses import replace
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import pytest

from pygeoid.io._archive_identity import _archive_identity
from pygeoid.io._coefficient_replay import _coefficient_replay
from pygeoid.io._local_reopen import _local_reopen
from pygeoid.models import GlobalGravityModel

MEMBER = "models/a.gfc"
SIBLING = "models/b.gfc"
DATA = (
    b"modelname A\nproduct_type gravity_field\nearth_gravity_constant 4\n"
    b"radius 2\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
)


def digest(raw):
    return sha256(raw).hexdigest()


@pytest.fixture
def archives(tmp_path):
    original = tmp_path / "original.zip"
    repacked = tmp_path / "repacked.zip"
    for path, compression, order, other, comment in (
        (original, ZIP_STORED, (MEMBER, SIBLING), b"2", b"old"),
        (repacked, ZIP_DEFLATED, (SIBLING, MEMBER), b"3", b"new"),
    ):
        with ZipFile(path, "w") as archive:
            archive.comment = comment
            for name in order:
                info = ZipInfo(name, date_time=(2024, 1, 2, 3, 4, 6))
                info.compress_type = compression
                raw = (
                    DATA
                    if name == MEMBER
                    else DATA.replace(b"0 0 1 0", b"0 0 " + other + b" 0")
                )
                archive.writestr(info, raw)
    # Independent controls: both valid archives, exact equal member bytes,
    # distinct sibling bytes, changed compression/order and outer digest.
    with ZipFile(original) as left, ZipFile(repacked) as right:
        assert left.testzip() is None and right.testzip() is None
        assert left.read(MEMBER) == right.read(MEMBER) == DATA
        assert left.read(SIBLING) != right.read(SIBLING)
        assert left.namelist() == right.namelist()[::-1]
        assert left.getinfo(MEMBER).compress_type != right.getinfo(MEMBER).compress_type
    assert digest(original.read_bytes()) != digest(repacked.read_bytes())
    return original, repacked


def test_unpinned_reader_and_pinned_reopen_distinguish_container(archives, tmp_path):
    original, repacked = archives
    before = [path.read_bytes() for path in archives]
    a, b = [
        GlobalGravityModel.from_file(path, member=MEMBER, frame="F")
        for path in archives
    ]
    assert a.coefficients.cosine.tolist() == b.coefficients.cosine.tolist() == [1.0]
    assert a.source.sha256 == digest(before[0])
    assert b.source.sha256 == digest(before[1])
    assert a.source.member == b.source.member == MEMBER
    note = f"Selected content SHA-256 {digest(DATA)}"
    assert note in a.source.notes and note in b.source.notes
    # Ordinary decode reports new identity; pin-based reopen must refuse it.
    with pytest.raises(ValueError, match="source identity"):
        _local_reopen(a.source, repacked, frame="F", zero_degrees=())
    assert (
        _local_reopen(b.source, repacked, frame="F", zero_degrees=()).source == b.source
    )
    relocated = tmp_path / "relocated.bin"
    relocated.write_bytes(before[0])
    assert (
        _local_reopen(a.source, relocated, frame="F", zero_degrees=()).source
        == a.source
    )

    # A different but valid member is not the selected member even though
    # the enclosing archive digest is unchanged. Missing names are refused.
    assert GlobalGravityModel.from_file(
        repacked, member=SIBLING
    ).coefficients.cosine.tolist() == [3.0]
    with pytest.raises(ValueError, match="source identity"):
        _local_reopen(
            replace(b.source, member=SIBLING), repacked, frame="F", zero_degrees=()
        )
    with pytest.raises(ValueError):
        _local_reopen(
            replace(b.source, member=MEMBER.upper()),
            repacked,
            frame="F",
            zero_degrees=(),
        )
    assert [path.read_bytes() for path in archives] == before


@pytest.mark.parametrize("exact_archive", [False, True])
def test_independent_archive_and_replay_pins(archives, tmp_path, exact_archive):
    original, repacked = archives
    before = [path.read_bytes() for path in archives]
    old, new = map(digest, before)
    content = digest(DATA)
    budgets = dict(source_limit=max(map(len, before)), content_limit=len(DATA))
    assert _archive_identity(
        original, member=MEMBER, source_sha256=old, content_sha256=content, **budgets
    ) == (old, content, MEMBER)
    with pytest.raises(ValueError, match="Stale archive"):
        _archive_identity(
            repacked,
            member=MEMBER,
            source_sha256=old,
            content_sha256=content,
            **budgets,
        )
    assert _archive_identity(
        repacked, member=MEMBER, source_sha256=new, content_sha256=content, **budgets
    ) == (new, content, MEMBER)

    destination = tmp_path / ("copy.zip" if exact_archive else "copy.gfc")
    destination.write_bytes(b"prior")
    options = dict(
        source_member=MEMBER,
        source_sha256=new,
        content_sha256=content,
        exact_archive=exact_archive,
        overwrite=True,
        **budgets,
    )
    # Replay pins are independently enforced for both output modes.
    with pytest.raises(ValueError, match="digest mismatch"):
        _coefficient_replay(
            repacked, destination, **(options | dict(source_sha256=old))
        )
    assert destination.read_bytes() == b"prior"
    for wrong in (SIBLING, MEMBER.upper()):
        with pytest.raises(ValueError):
            _archive_identity(
                repacked,
                member=wrong,
                source_sha256=new,
                content_sha256=content,
                **budgets,
            )
        with pytest.raises(ValueError):
            _coefficient_replay(
                repacked, destination, **(options | dict(source_member=wrong))
            )
        assert destination.read_bytes() == b"prior"
    assert _coefficient_replay(repacked, destination, **options) == (
        new,
        content,
        MEMBER,
    )
    assert destination.read_bytes() == (before[1] if exact_archive else DATA)
    assert [path.read_bytes() for path in archives] == before
    assert not list(tmp_path.glob(".model-*"))
