from dataclasses import replace
from zipfile import ZipFile

import pytest

from pygeoid.io import read_icgem
from pygeoid.models import GlobalGravityModel, GravityModel

RAW = b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\nradius 6e6\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0\n"


def test_methods(tmp_path):
    p = tmp_path / "noextension"
    p.write_bytes(RAW)
    assert GlobalGravityModel is GravityModel
    m = GravityModel.from_file(p)
    assert m.source == read_icgem(p).source
    assert m.coefficients.cosine[0] == 1
    out = tmp_path / "out.zip"
    m.to_file(out, member="a.gfc")
    z = GravityModel.from_file(out)
    assert z.source.member == "a.gfc" and z.coefficients.cosine[0] == 1
    with pytest.raises((FileExistsError, ValueError)):
        m.to_file(out, member="a.gfc")
    before = out.read_bytes()
    with pytest.raises(ValueError):
        replace(m, frame="F").to_file(out, member="a.gfc", overwrite=True)
    assert out.read_bytes() == before
    with ZipFile(out, "a") as zip:
        zip.writestr("b", RAW)
    with pytest.raises(ValueError):
        GravityModel.from_file(out)
    assert GravityModel.from_file(out, member="b").source.member == "b"
    p.write_bytes(b"bad")
    with pytest.raises(ValueError):
        GravityModel.from_file(p, format="icgem")


def test_single_file_selection_and_bounds(tmp_path, monkeypatch):
    from pygeoid.io import _model_input

    path = tmp_path / "misleading.txt"
    with ZipFile(path, "w") as archive:
        archive.writestr("directory/", b"")
    with pytest.raises(ValueError, match="unique"):
        GlobalGravityModel.from_file(path)

    with ZipFile(path, "a") as archive:
        archive.writestr("directory/model", RAW)
    with pytest.raises(ValueError, match="unique"):
        read_icgem(path)
    selected = GlobalGravityModel.from_file(path)
    assert selected.source == read_icgem(path, member="directory/model").source
    with monkeypatch.context() as context:
        context.setattr(_model_input, "_CONTENT_LIMIT", len(RAW) - 1)
        with pytest.raises(ValueError, match="budget"):
            GlobalGravityModel.from_file(path)
    with ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate"):
        archive.writestr("directory/model", RAW)
    for member in (None, "directory/model"):
        with pytest.raises(ValueError, match="unique"):
            GlobalGravityModel.from_file(path, member=member)


def test_method_overwrite_and_metadata(tmp_path):
    from pygeoid.io import write_icgem

    path = tmp_path / "misleading.dat"
    path.write_bytes(RAW)
    model = GlobalGravityModel.from_file(path)
    before = model.source
    with pytest.raises(ValueError, match="infer"):
        model.to_file(path, overwrite=True)
    assert path.read_bytes() == RAW
    model.to_file(path, format="icgem", overwrite=True)
    assert model.source == before
    assert GlobalGravityModel.from_file(path).source.sha256 != before.sha256
    canonical = path.read_bytes()
    for data, degrees in (
        (RAW.replace(b"max_degree 0", b"max_degree 1"), (1,)),
        (RAW.replace(b"errors no", b"errors formal").rstrip() + b" 0 2", ()),
    ):
        source = tmp_path / "source"
        source.write_bytes(data)
        incomplete = GlobalGravityModel.from_file(source, zero_degrees=degrees)
        with pytest.raises(ValueError, match="source notes"):
            incomplete.to_file(path, format="icgem", overwrite=True)
        with pytest.raises(ValueError, match="source notes"):
            write_icgem(incomplete, path, overwrite=True)
        assert path.read_bytes() == canonical
