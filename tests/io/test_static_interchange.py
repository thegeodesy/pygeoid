from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io import read_icgem
from pygeoid.io._coefficient_replay import _coefficient_replay
from pygeoid.io._static_export import _static_export
from pygeoid.models import GlobalGravityModel


@pytest.mark.parametrize("tide", [None, "zero-tide", "tide-free", "mean-tide"])
@pytest.mark.parametrize(
    "names", [(), ("formal",), ("calibrated",), ("calibrated", "formal")]
)
def test_table(tmp_path, tide, names):
    errors = {k: Harmonics([2 if k == "calibrated" else 3], [0]) for k in names}
    model = GlobalGravityModel(
        name="X",
        body="Earth",
        tide_system=tide,
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([-0.0], [0]),
        errors=errors,
    )
    path = tmp_path / "a.gfc"
    _static_export(model, path, metadata="reject")
    label = tide.replace("-", "_") if tide else "unknown"
    suffix = "".join(" 2.0 0.0" if k == "calibrated" else " 3.0 0.0" for k in names)
    expected = (
        f"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4.0\nradius 2.0\nmax_degree 0\nerrors {'_and_'.join(names) or 'no'}\nnorm fully_normalized\ntide_system {label}\nend_of_head\ngfc 0 0 -0.0 0.0{suffix}\n"
    ).encode()
    assert path.read_bytes() == expected and np.signbit(
        read_icgem(path).coefficients.cosine[0]
    )
    with pytest.raises(ValueError):
        _static_export(
            replace(model, frame="F"), path, overwrite=True, metadata="reject"
        )
    assert path.read_bytes() == expected
    raw = (
        expected.replace(b"\n", b"\r\n", 2).replace(b"-0.0", b"-0D0").rstrip()
        + b" comment \xe9"
    )
    path.write_bytes(raw)
    dest = tmp_path / "b.gfc"
    digest = sha256(raw).hexdigest()
    _coefficient_replay(
        path,
        dest,
        source_sha256=digest,
        content_sha256=digest,
        source_limit=1000,
        content_limit=1000,
    )
    assert dest.read_bytes() == raw
