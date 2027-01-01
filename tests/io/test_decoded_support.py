import numpy as np
import pytest

from pygeoid.io import read_icgem

HEAD = """modelname X
product_type gravity_field
earth_gravity_constant 4e14
radius 6e6
max_degree 1
errors calibrated_and_formal
end_of_head
"""


def test_seen(tmp_path):
    path = tmp_path / "x"
    path.write_text(HEAD + "gfc 0 0 1 0 2 3 4 5\n")
    model = read_icgem(path, zero_degrees=(x for x in [np.int8(1)]))
    np.testing.assert_array_equal(model.coefficients.cosine, [1, 0, 0])
    assert model.errors["calibrated"].cosine[0] == 2
    assert model.errors["formal"].cosine[0] == 4
    assert any("omitted" in n for n in model.source.notes)
    assert sum("Inactive" in n for n in model.source.notes) == 2
    for bad in ((), (np.ma.masked,), (True,)):
        with pytest.raises(ValueError):
            read_icgem(path, zero_degrees=bad)
    path.write_text(HEAD + "gfc 1 1 0 0 0 0 0 0\ngfc 0 0 1 0 0 0 0 0\n")
    with pytest.raises(ValueError, match="Incomplete"):
        read_icgem(path)
    path.write_text(
        HEAD + "gfc 1 1 0 0 0 0 0 0\ngfc 0 0 1 0 0 0 0 0\ngfc 1 0 0 0 0 0 0 0\n"
    )
    model = read_icgem(path)
    assert not any("omitted" in n for n in model.source.notes)
