from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io import read_icgem
from pygeoid.io._static_export import _static_export
from pygeoid.models import GlobalGravityModel, ModelSource


@pytest.mark.parametrize("archive", [False, True])
def test_export(tmp_path, archive):
    m = GlobalGravityModel(
        name="S",
        body="Earth",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        tide_system=None,
        coefficients=Harmonics([1, -2, 3], [0, 0, -1]),
        errors={k: Harmonics([1] * 3, [0, 0, 1]) for k in ("formal", "calibrated")},
    )
    p = tmp_path / ("data.zip" if archive else "data.custom")
    member = "dir/x" if archive else None
    kw = dict(format="icgem", member=member, metadata="reject")
    _static_export(m, p, **kw)
    raw = p.read_bytes()
    actual = read_icgem(p, member=member)
    np.testing.assert_array_equal(actual.coefficients.cosine, m.coefficients.cosine)
    assert set(actual.errors) == set(m.errors)
    plain = tmp_path / "copy.gfc"
    _static_export(actual, plain, metadata="omit")
    copy = read_icgem(plain)
    for key, errors in m.errors.items():
        np.testing.assert_array_equal(copy.errors[key].cosine, errors.cosine)
        np.testing.assert_array_equal(copy.errors[key].sine, errors.sine)

    with pytest.raises(FileExistsError):
        _static_export(m, p, **kw)
    with pytest.raises(ValueError):
        _static_export(m.select(min_degree=1), p, overwrite=True, **kw)
    assert p.read_bytes() == raw
    for note in (
        "Degree 1 omitted and set to zero by request",
        "Inactive formal sigma S(0,0) = 1",
        "Selected content SHA-256 missing",
    ):
        with pytest.raises(ValueError):
            _static_export(
                replace(m, source=ModelSource("x", "a" * 64, notes=(note,))),
                p,
                overwrite=True,
                **(kw | {"metadata": "omit"}),
            )
    assert p.read_bytes() == raw
