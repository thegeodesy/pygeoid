from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.models import GlobalGravityModel

RAW = b"""modelname Snapshot
product_type gravity_field
earth_gravity_constant 4e14
radius 6e6
max_degree 0
errors formal
end_of_head
gfc 0 0 1 0 2e-7 0
"""


def test_snapshot_after_source_changes_and_named_override(tmp_path):
    source = tmp_path / "source.data"
    source.write_bytes(RAW)
    model = GlobalGravityModel.from_file(source, format="ICGEM")
    original_id = model.source
    assert original_id.sha256 == sha256(RAW).hexdigest()
    # A new, valid file at the original name must not change the model.
    changed = RAW.replace(b"gfc 0 0 1 ", b"gfc 0 0 2 ")
    source.write_bytes(changed)
    assert GlobalGravityModel.from_file(source).coefficients.cosine[0] == 2
    archive = tmp_path / "copied.ZIP"
    with pytest.raises(ValueError, match="infer"):
        model.to_file(archive, member="nested/model.data")
    assert not archive.exists()
    model.to_file(archive, member="nested/model.data", format="ICGEM")
    digest = sha256(archive.read_bytes()).hexdigest()
    with ZipFile(archive) as z:
        assert z.namelist() == ["nested/model.data"]
        tokens = z.read("nested/model.data").splitlines()[-1].split()
        assert tokens[:3] == [b"gfc", b"0", b"0"]
        assert float(tokens[3]) == 1
        assert float(tokens[5]) == 2e-7
    replay = GlobalGravityModel.from_file(archive, member="nested/model.data")
    assert replay.source.sha256 == digest
    assert replay.source.member == "nested/model.data"
    assert model.source == original_id
    assert source.read_bytes() == changed
    target = tmp_path / "copied.GFC"
    model.to_file(target)
    assert GlobalGravityModel.from_file(target).coefficients.cosine[0] == 1
    before = archive.read_bytes()
    with pytest.raises(FileExistsError):
        model.to_file(archive, member="nested/model.data", format="ICGEM")
    assert archive.read_bytes() == before


def test_source_io_error_and_explicit_frame_loss(tmp_path):
    absent = tmp_path / "absent.gfc"
    with pytest.raises(FileNotFoundError):
        GlobalGravityModel.from_file(absent)
    directory = tmp_path / "dir.gfc"
    directory.mkdir()
    with pytest.raises(ValueError, match="regular"):
        GlobalGravityModel.from_file(directory)
    source = tmp_path / "source"
    source.write_bytes(RAW)
    with pytest.raises(ValueError):
        GlobalGravityModel.from_file(source, format="json")
    model = GlobalGravityModel.from_file(source, frame="declared")
    target = tmp_path / "dest.gfc"
    target.write_bytes(b"previous output")
    with pytest.raises(ValueError, match="frame"):
        model.to_file(target, overwrite=True)
    plain = GlobalGravityModel.from_file(source)
    for path in (tmp_path / "out.gfc.gz", tmp_path / "out.zip"):
        with pytest.raises(ValueError):
            plain.to_file(path, format="icgem")
        assert not path.exists()
    assert target.read_bytes() == b"previous output"
    assert source.read_bytes() == RAW
