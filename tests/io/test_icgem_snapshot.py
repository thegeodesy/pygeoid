from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from pygeoid.io import _coefficient_stream as streams
from pygeoid.io import _icgem as decoder

DATA = (
    b"modelname Synthetic\nproduct_type gravity_field\n"
    b"earth_gravity_constant 4D14\nradius 6D6\n"
    b"max_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0"
)


def test_snapshot(tmp_path, monkeypatch):
    plain = tmp_path / "model.gfc"
    plain.write_bytes(DATA)
    direct = decoder.read_icgem(plain)
    assert direct.source.sha256 == sha256(DATA).hexdigest()
    before = direct.source.notes
    z = tmp_path / "archive.zip"
    with ZipFile(z, "w", compression=ZIP_DEFLATED) as f:
        f.writestr("dir/model.gfc", DATA)
    actual = decoder.read_icgem(z, member="dir/model.gfc")
    assert actual.coefficients.cosine.tolist() == [1.0]
    assert actual.source.sha256 == sha256(z.read_bytes()).hexdigest()
    assert actual.source.member == "dir/model.gfc"
    assert actual.source.notes == (
        *before,
        f"Selected content SHA-256 {sha256(DATA).hexdigest()}",
    )
    assert not (tmp_path / "dir").exists()
    original = decoder._decode
    observed = []

    def mutate(stream, *args):
        observed.append(stream)
        plain.write_bytes(b"changed after verification")
        return original(stream, *args)

    monkeypatch.setattr(decoder, "_decode", mutate)
    assert decoder.read_icgem(plain).source.sha256 == sha256(DATA).hexdigest()
    assert observed[0].closed


def test_errors(tmp_path, monkeypatch):
    p = tmp_path / "x"
    p.write_bytes(DATA)
    monkeypatch.setattr(decoder, "_CONTENT_LIMIT", len(DATA) - 1)
    with pytest.raises(ValueError, match="budget"):
        decoder.read_icgem(p)
    monkeypatch.setattr(decoder, "_CONTENT_LIMIT", len(DATA))
    assert decoder.read_icgem(p).coefficients.cosine.tolist() == [1.0]
    z = tmp_path / "z.zip"
    with ZipFile(z, "w", compression=ZIP_DEFLATED) as f:
        f.writestr("x", DATA + b" ")
    with pytest.raises(ValueError, match="budget"):
        decoder.read_icgem(z, member="x")
    with pytest.warns(UserWarning):
        with ZipFile(z, "a") as f:
            f.writestr("x", DATA)
    with pytest.raises(ValueError, match="unique"):
        decoder.read_icgem(z, member="x")
    z.write_bytes(z.read_bytes()[:20])
    with pytest.raises(ValueError, match="ZIP"):
        decoder.read_icgem(z, member="x")
    original = streams._copy

    def mutate(src, dst, limit):
        result = original(src, dst, limit)
        p.write_bytes(b"replacement")
        return result

    monkeypatch.setattr(streams, "_copy", mutate)
    with pytest.raises(ValueError, match="changed"):
        decoder.read_icgem(p)


def test_metadata(tmp_path, monkeypatch):
    path = tmp_path / "z.zip"
    with ZipFile(path, "w") as z:
        for i in range(700):
            z.writestr(f"model{i:04d}" + "x" * 60, DATA)
    monkeypatch.setattr(decoder, "_METADATA_LIMIT", 65557)
    with pytest.raises(ValueError, match="metadata"):
        decoder.read_icgem(path, member="model0000" + "x" * 60)
