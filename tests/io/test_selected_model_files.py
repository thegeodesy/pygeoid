from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io import read_icgem, write_icgem
from pygeoid.models import GlobalGravityModel


def test_selected_errors(tmp_path):
    h = Harmonics([1, 2, 3, 4, 5, 6], [0, 0, -3, 0, -5, -6])
    ea = Harmonics([1] * 6, [0, 0, 1, 0, 1, 1])
    eb = Harmonics([2] * 6, [0, 0, 2, 0, 2, 2])
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=h,
        errors={"formal": eb, "calibrated": ea},
    )
    s = m.select(max_degree=1)
    assert type(s) is GlobalGravityModel
    direct = tmp_path / "cut.gfc"
    archive = tmp_path / "cut.zip"
    s.to_file(direct)
    write_icgem(s, archive, member="cut.gfc")
    raw = direct.read_bytes()
    with ZipFile(archive) as z:
        assert z.read("cut.gfc") == raw
    table = [
        line.split()
        for line in raw.decode("ascii").splitlines()
        if line.startswith("gfc ")
    ]
    assert table == [
        ["gfc", "0", "0", "1.0", "0.0", "1.0", "0.0", "2.0", "0.0"],
        ["gfc", "1", "0", "2.0", "0.0", "1.0", "0.0", "2.0", "0.0"],
        ["gfc", "1", "1", "3.0", "-3.0", "1.0", "1.0", "2.0", "2.0"],
    ]
    r = read_icgem(archive, member="cut.gfc")
    assert r.source.sha256 == sha256(archive.read_bytes()).hexdigest()
    assert f"Selected content SHA-256 {sha256(raw).hexdigest()}" in r.source.notes
    with pytest.raises(ValueError):
        m.select(min_degree=1).to_file(direct, overwrite=True)
    assert direct.read_bytes() == raw
