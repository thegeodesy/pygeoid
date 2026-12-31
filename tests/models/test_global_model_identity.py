"""The longer public name preserves the existing class identity."""

import subprocess
import sys
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy.numerics import Harmonics

from pygeoid import u
from pygeoid.io import read_icgem
from pygeoid.models import GlobalGravityModel, GravityModel, ModelSource, evaluate_model


@pytest.mark.parametrize(
    "order",
    [
        "from pygeoid.models import GlobalGravityModel; "
        "from pygeoid.models import GravityModel",
        "from pygeoid.models import GravityModel; "
        "from pygeoid.models import GlobalGravityModel",
    ],
)
def test_identity_in_fresh_interpreter(order):
    subprocess.run(
        [
            sys.executable,
            "-c",
            order
            + """
from pygeoid.models import __all__
from pygeoid.models._model import GravityModel as original
assert GlobalGravityModel is GravityModel is original
assert GlobalGravityModel.__name__ == 'GravityModel'
assert GlobalGravityModel.__module__ == 'pygeoid.models._model'
assert {'GlobalGravityModel', 'GravityModel'} <= set(__all__)
""",
        ],
        check=True,
    )


def test_construction_and_selection():
    source = ModelSource("synthetic.gfc", "a" * 64)
    model = GlobalGravityModel(
        name="Test",
        body="Earth",
        tide_system=None,
        gm=16 * u.m**3 / u.s**2,
        radius=2 * u.m,
        source=source,
        coefficients=Harmonics([1, 2, 3], [0, 0, -4]),
        errors={"formal": Harmonics([0.1, 0.2, 0.3], [0, 0, 0.4])},
    )
    assert type(model) is GravityModel is GlobalGravityModel
    part = model.select(max_degree=0)
    assert type(part) is GravityModel
    assert part.source == source
    np.testing.assert_array_equal(part.errors["formal"].cosine, [0.1])
    np.testing.assert_array_equal(model.coefficients.cosine, [1, 2, 3])
    np.testing.assert_array_equal(model.errors["formal"].sine, [0, 0, 0.4])
    with pytest.raises(ValueError):
        part.select(max_degree=1)


def test_read_and_evaluate(tmp_path):
    p = tmp_path / "synthetic.gfc"
    p.write_text(
        "product_type gravity_field\nmodelname Test\n"
        "earth_gravity_constant 16\nradius 2\nmax_degree 0\n"
        "errors formal\nend_of_head\ngfc 0 0 1 0 .1 0\n"
    )
    m = read_icgem(p)
    assert type(m) is GlobalGravityModel
    assert m.source.sha256 == sha256(p.read_bytes()).hexdigest()
    np.testing.assert_array_equal(m.errors["formal"].cosine, [0.1])
    result = evaluate_model(m, [0, 90] * u.deg, [0, 120] * u.deg, [4, 8] * u.m)
    assert result.model is m
    np.testing.assert_allclose(
        result.harmonics.field.potential.m_as(u.m**2 / u.s**2), [4, 2], rtol=2e-15
    )
    np.testing.assert_allclose(
        result.harmonics.field.outward.m_as(u.m / u.s**2), [-1, -0.25], rtol=2e-15
    )
