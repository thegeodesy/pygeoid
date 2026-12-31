from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from pygeoid.io import _coefficient_stream as module


def open_stream(path, **kw):
    return module._coefficient_stream(
        path,
        source_limit=kw.pop("source_limit", 10000),
        content_limit=kw.pop("content_limit", 1000),
        **kw,
    )


def test_plain_and_cleanup(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc\r\n")
    with open_stream(p) as (s, raw, content, member):
        assert raw == content == sha256(b"abc\r\n").hexdigest()
        assert member is None and s.read() == b"abc\r\n"
        assert not s.writable()
        p.write_bytes(b"changed")
        s.seek(0)
        assert s.read() == b"abc\r\n"
    assert s.closed
    with pytest.raises(RuntimeError):
        with open_stream(p) as (s, *_):
            raise RuntimeError("consumer")
    assert s.closed
    with pytest.raises(ValueError, match="Member"):
        with open_stream(p, member="x"):
            pass
    for budgets in [dict(source_limit=2), dict(content_limit=2)]:
        with pytest.raises(ValueError, match="budget"):
            with open_stream(p, **budgets):
                pass


def test_archive_and_limits(tmp_path):
    p = tmp_path / "z"
    with ZipFile(p, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("dir/x", b"a" * 100)
        z.writestr("dir/", b"")
    with open_stream(p, member="dir/x", content_limit=100) as (s, raw, content, name):
        assert name == "dir/x" and raw == sha256(p.read_bytes()).hexdigest()
        assert content == sha256(b"a" * 100).hexdigest() and s.read() == b"a" * 100
    assert s.closed and not (tmp_path / "dir").exists()
    for member in [None, "x", "dir/"]:
        with pytest.raises(ValueError, match="unique"):
            with open_stream(p, member=member):
                pass
    with pytest.raises(ValueError, match="budget"):
        with open_stream(p, member="dir/x", content_limit=99):
            pass
    with pytest.warns(UserWarning):
        with ZipFile(p, "a") as z:
            z.writestr("dir/x", b"b")
    with pytest.raises(ValueError, match="unique"):
        with open_stream(p, member="dir/x"):
            pass


def test_crc_and_truncation(tmp_path):
    p = tmp_path / "z"
    with ZipFile(p, "w") as z:
        z.writestr("x", b"unique payload")
    original = p.read_bytes()
    p.write_bytes(original.replace(b"unique payload", b"broken payload"))
    with pytest.raises(ValueError, match="ZIP member"):
        with open_stream(p, member="x"):
            pass
    p.write_bytes(original[:20])
    with pytest.raises(ValueError, match="ZIP"):
        with open_stream(p, member="x"):
            pass


def test_mutation(tmp_path, monkeypatch):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    copy = module._copy

    def mutate(src, dst, limit):
        result = copy(src, dst, limit)
        p.write_bytes(b"longer")
        return result

    monkeypatch.setattr(module, "_copy", mutate)
    with pytest.raises(ValueError, match="changed"):
        with open_stream(p):
            pass


def test_metadata_budget(tmp_path):
    p = tmp_path / "large-directory.zip"
    with ZipFile(p, "w") as z:
        for n in range(700):
            z.writestr(f"entry{n:04d}" + "x" * 60, b"a")
    with pytest.raises(ValueError, match="metadata"):
        with open_stream(
            p, member="entry0000" + "x" * 60, source_limit=500000, metadata_limit=65557
        ):
            pass


@pytest.mark.parametrize(
    "old, new",
    [(b"X_Y", b"X\x00Y"), (b"PK\x01\x02", b"----")],
)
def test_invalid_archive_names_and_directory(tmp_path, old, new):
    path = tmp_path / "model.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("X_Y", b"synthetic")
    path.write_bytes(path.read_bytes().replace(old, new))
    # A truncated name in ZipInfo.filename must not count as an exact match.
    with pytest.raises(ValueError, match="ZIP"):
        with open_stream(path, member="X"):
            pass
