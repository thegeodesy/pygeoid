import tarfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from thegeodesy.numerics import harmonic_index

from pygeoid import u
from pygeoid.io import read_icgem

MODEL = """modelname ignored
begin_of_head
modelname Example
earth_gravity_constant 3.986004415D+14
radius 6378136.3
max_degree 1
errors calibrated_and_formal (both)
product_type gravity_field
format icgem2.0
end_of_head ===================================
gfc 1 1 -1d-4 2e-6 3 4 5 6 comment
gfc 0 0 0 0 0 0 0 0
gfc 1 0 4e-3 0 7 0 8 0
"""


@pytest.fixture
def example(tmp_path):
    path = tmp_path / "input.gfc"
    path.write_text(MODEL)
    return path


def test_two_error_kinds_and_order(example):
    model = read_icgem(example)
    assert model.name == "Example"
    assert model.body == "Earth"
    assert model.frame is None and model.tide_system is None
    assert model.source.sha256 == sha256(example.read_bytes()).hexdigest()
    np.testing.assert_array_equal(model.coefficients.cosine, [0, 4.0e-3, -1.0e-4])
    np.testing.assert_array_equal(model.errors["calibrated"].sine, [0, 0, 4])
    np.testing.assert_array_equal(model.errors["formal"].cosine, [0, 8, 5])


def test_archive_member(tmp_path):
    path = tmp_path / "input.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("other.gfc", "")
        archive.writestr("edition/model.gfc", MODEL)
    for member in (None, "model.gfc", "absent"):
        with pytest.raises(ValueError):
            read_icgem(path, member=member)
    model = read_icgem(path, member="edition/model.gfc", frame="F")
    assert model.source.sha256 == sha256(path.read_bytes()).hexdigest()
    assert model.source.member == "edition/model.gfc"
    assert model.frame == "F"
    assert not (tmp_path / "edition").exists()


def test_egm96(tmp_path):
    source = Path(__file__).parents[1] / "earth/gravity/data/egm96.gfc.tar.gz"
    path = tmp_path / "egm96.gfc"
    with tarfile.open(source) as archive:
        path.write_bytes(archive.extractfile("egm96.gfc").read())
    with pytest.raises(ValueError, match="Incomplete"):
        read_icgem(path)
    model = read_icgem(path, zero_degrees=(1,))
    assert model.degree == 360
    assert "Inactive formal sigma S(360,0) = 0.50033977e-10" in model.source.notes
    assert model.errors["formal"].sine[harmonic_index(360, 0)] == 0
    assert model.gm.m_as(u.m**3 / u.s**2) == 398600441500000.0
    assert model.radius.m_as(u.m) == 6378136.3
    assert model.tide_system == "tide-free"
    assert any("Degree 1 omitted" in note for note in model.source.notes)
    np.testing.assert_array_equal(model.coefficients.cosine[:3], [1, 0, 0])
    assert model.coefficients.cosine[harmonic_index(2, 0)] == -0.484165371736e-3
    assert model.errors["formal"].sine[-1] == 0.50033977e-10
    assert model.coefficients.sine[-1] == -0.830224945525e-10


@pytest.mark.parametrize(
    "old,new",
    [
        ("gfc 1 0", "gfct 1 0"),
        ("gfc 1 0", "gfc 1 1"),
        ("2e-6", "nan"),
        ("2e-6", "1D-400"),
        ("4e-3 0", "4e-3 2"),
        ("3 4 5 6", "3 4"),
        ("3 4 5 6", "3 4 -5 6"),
        ("gfc 0 0", "gfc 0 1"),
        ("end_of_head", "norm unnormalized\nend_of_head"),
        ("end_of_head", "radius 7\nend_of_head"),
        ("end_of_head", "stop"),
        ("max_degree 1", "max_degree 999999"),
        ("product_type", "missing"),
        ("Example", ""),
        ("gravity_field", "other"),
    ],
)
def test_invalid(example, old, new):
    example.write_text(MODEL.replace(old, new))
    with pytest.raises(ValueError):
        read_icgem(example)


def test_requested_absences_must_be_absent(example):
    for degrees in [[1], [0], [True], [1, 1]]:
        with pytest.raises(ValueError):
            read_icgem(example, zero_degrees=degrees)
    with pytest.raises(ValueError):
        read_icgem(example, member="bad")


def test_duplicate_member_names_are_ambiguous(tmp_path):
    path = tmp_path / "twice.zip"
    with ZipFile(path, "w") as data:
        data.writestr("test.gfc", MODEL)
        with pytest.warns(UserWarning, match="Duplicate"):
            data.writestr("test.gfc", MODEL)
    with pytest.raises(ValueError, match="unique"):
        read_icgem(path, member="test.gfc")


@pytest.mark.parametrize(
    "entry", ["NORM unnormalized", "gravity_constant 2", "TRND 1 1 1 2"]
)
def test_ambiguous_keys(example, entry):
    text = (
        MODEL + entry
        if entry.startswith("TRND")
        else MODEL.replace("end_of_head", entry + "\nend_of_head")
    )
    example.write_text(text)
    with pytest.raises(ValueError):
        read_icgem(example)
