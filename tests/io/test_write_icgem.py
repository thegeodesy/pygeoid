from dataclasses import replace

import pytest

from pygeoid.io import read_icgem, write_icgem


def test_writer(tmp_path):
    p = tmp_path / "source"
    p.write_text(
        "modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\nradius 6e6\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
    )
    m = read_icgem(p)
    for path, member in ((tmp_path / "out", None), (tmp_path / "out.zip", "model")):
        write_icgem(m, path, member=member)
        actual = read_icgem(path, member=member)
        assert actual.coefficients.cosine[0] == 1 and actual.source.file == path.name
        with pytest.raises((FileExistsError, ValueError)):
            write_icgem(m, path, member=member)
        old = path.read_bytes()
        with pytest.raises(ValueError):
            write_icgem(replace(m, frame="F"), path, member=member, overwrite=True)
        assert path.read_bytes() == old
        write_icgem(m, path, member=member, overwrite=True)
