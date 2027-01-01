from dataclasses import replace
from zipfile import ZipFile

import pytest

from pygeoid.io import read_icgem
from pygeoid.io._local_reopen import _local_reopen


@pytest.mark.parametrize("archive", [False, True])
def test_reopen(tmp_path, archive):
    raw = b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\nradius 6e6\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
    p = tmp_path / "source"
    member = "model.gfc" if archive else None
    if archive:
        with ZipFile(p, "w") as z:
            z.writestr(member, raw)
    else:
        p.write_bytes(raw)
    source = read_icgem(p, member=member).source
    moved = tmp_path / "moved"
    p.rename(moved)
    result = _local_reopen(source, moved, frame="F", zero_degrees=())
    assert result.source == source and result.frame == "F"
    assert result.coefficients.cosine.tolist() == [1.0]
    for invalid in (replace(source, sha256="a" * 64), replace(source, notes=())):
        with pytest.raises(ValueError):
            _local_reopen(invalid, moved, frame="F", zero_degrees=())
