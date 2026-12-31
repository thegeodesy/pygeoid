from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io import read_icgem
from pygeoid.io._static_gfc import _encode_static_gfc
from pygeoid.models import GlobalGravityModel


@pytest.mark.parametrize(
    "names", [(), ("formal",), ("calibrated",), ("calibrated", "formal")]
)
def test_encode(tmp_path, names):
    coeff = Harmonics([1.0, -2.0, np.nextafter(0.1, 1)], [0.0, 0.0, 0.3])
    sig = Harmonics([0.01, 0.02, 0.03], [0, 0, 0.04])
    model = GlobalGravityModel(
        name="X",
        body="Earth",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        tide_system=None,
        coefficients=coeff,
        errors=dict.fromkeys(names, sig),
    )
    out = BytesIO()
    _encode_static_gfc(model, out, metadata="reject")
    raw = out.getvalue()
    assert raw.splitlines()[-3] == b"gfc 0 0 1.0 0.0" + b" 0.01 0.0" * len(names)
    path = tmp_path / "x.gfc"
    path.write_bytes(raw)
    restored = read_icgem(path)
    np.testing.assert_array_equal(restored.coefficients.cosine, coeff.cosine)
    np.testing.assert_array_equal(restored.coefficients.sine, coeff.sine)
    assert set(restored.errors) == set(names)
    out = BytesIO()
    with pytest.raises(ValueError):
        _encode_static_gfc(model.select(min_degree=1), out, metadata="omit")
    assert out.getvalue() == b""


def test_source_assumptions_and_header_limits(tmp_path):
    raw = (
        b"modelname Static\nproduct_type gravity_field\nearth_gravity_constant 1\n"
        b"radius 1\nmax_degree 1\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
    )
    path = tmp_path / "model.gfc"
    path.write_bytes(raw)
    omitted = read_icgem(path, zero_degrees=(1,))
    path.write_bytes(
        raw.replace(b"max_degree 1", b"max_degree 0")
        .replace(b"errors no", b"errors formal")
        .replace(b"1 0\n", b"1 0 1 2\n")
    )
    inactive = read_icgem(path)
    path.write_bytes(raw + b"gfc 1 0 0 0\ngfc 1 1 0 0")
    complete = read_icgem(path)
    stream = BytesIO()
    for invalid in (
        omitted,
        inactive,
        replace(complete, name="x" * 65526),
        replace(complete, name="x\x00y"),
        replace(complete, source=replace(complete.source, notes=("Unclear coverage",))),
    ):
        with pytest.raises(ValueError):
            _encode_static_gfc(invalid, stream, metadata="omit")
        assert stream.tell() == 0
    _encode_static_gfc(replace(complete, name="x" * 65525), stream, metadata="omit")
    path.write_bytes(stream.getvalue())
    assert read_icgem(path).name == "x" * 65525
