from dataclasses import replace
from zipfile import ZipFile

import pytest

from pygeoid.io import write_icgem
from pygeoid.models import GlobalGravityModel


def test_file_detection_and_destination_pathlike(tmp_path):
    raw = b"""modelname X
product_type gravity_field
earth_gravity_constant 4e14
radius 6e6
max_degree 0
errors no
end_of_head
gfc 0 0 1 0
"""
    source = tmp_path / "input.GFC.txt"
    source.write_bytes(raw)
    m = GlobalGravityModel.from_file(source)
    assert GlobalGravityModel.from_file(source, format="ICGEM").source == m.source
    target = tmp_path / "canonical.GFC"
    m.to_file(target)
    explicit = tmp_path / "explicit.txt"
    m.to_file(explicit, format="icgem")
    direct = tmp_path / "direct.gfc"
    write_icgem(m, direct)
    canonical = target.read_bytes()
    assert explicit.read_bytes() == direct.read_bytes() == canonical
    archive = tmp_path / "mixed.ZIP"
    m.to_file(archive, member="nested/a.b.GFC")
    with ZipFile(archive) as z:
        assert z.read("nested/a.b.GFC") == canonical
    assert GlobalGravityModel.from_file(archive).source.member == "nested/a.b.GFC"
    for kwargs in (dict(format="json"), dict(member="a.gfc")):
        with pytest.raises(ValueError):
            m.to_file(target, overwrite=True, **kwargs)
        assert target.read_bytes() == canonical
    with pytest.raises(ValueError):
        replace(m, frame="F").to_file(target, overwrite=True)
    assert target.read_bytes() == canonical and source.read_bytes() == raw
