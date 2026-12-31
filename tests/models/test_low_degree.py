from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel, ModelSource
from pygeoid.models._low_degree import _replace_c20


def replacement():
    m = GlobalGravityModel(
        name="M",
        body="Earth",
        gm=4e14 * u.m**3 / u.s**2,
        radius=6e6 * u.m,
        tide_system="zero-tide",
        coefficients=Harmonics([1, 2, 3, 4, 5, 6], [0, 0, 7, 0, 8, 9]),
        source=ModelSource("old", "a" * 64),
        errors={"formal": Harmonics([1] * 6, [0, 0, 1, 0, 1, 1])},
    )
    kw = dict(
        month=(2024, 2),
        release="v1",
        correction_month=(2024, 2),
        correction_release="v1",
        correction_source=ModelSource("corrected", "b" * 64),
        value=-10.0,
        errors={"formal": 0.5},
        normalisation="fully_normalized",
        tide_system=m.tide_system,
        gm=m.gm,
        radius=m.radius,
    )
    return m, kw


def test_replace():
    m, kw = replacement()
    new = _replace_c20(m, **kw)
    np.testing.assert_array_equal(new.coefficients.cosine, [1, 2, 3, -10, 5, 6])
    np.testing.assert_array_equal(new.errors["formal"].cosine, [1, 1, 1, 0.5, 1, 1])
    assert m.coefficients.cosine[3] == 4 and new.source.sha256 == m.source.sha256
    with pytest.raises(ValueError, match="already"):
        _replace_c20(new, **kw)
    with pytest.raises(ValueError, match="monthly"):
        _replace_c20(m, **(kw | {"correction_month": (2024, 3)}))
    with pytest.raises(ValueError, match="errors"):
        _replace_c20(m, **(kw | {"errors": {}}))


def test_correction_identity_and_uncertainty():
    model, kw = replacement()
    src = ModelSource("solution.zip", "b" * 64, "c20.tab", ("verified revision",))
    new = _replace_c20(model, **(kw | {"correction_source": src}))
    assert any("c20.tab" in note for note in new.source.notes)
    assert any("verified revision" in note for note in new.source.notes)
    for edit in [
        dict(correction_month=(2024, 2.0)),
        dict(release=" ", correction_release=" "),
        dict(errors={"formal": True}),
        dict(correction_release="v2"),
        dict(radius=np.nextafter(6e6, np.inf) * u.m),
    ]:
        with pytest.raises(ValueError):
            _replace_c20(model, **(kw | edit))
    with pytest.raises(ValueError):
        _replace_c20(replace(model, tide_system=None), **(kw | {"tide_system": None}))
    with pytest.raises(ValueError):
        _replace_c20(model.select(max_degree=1), **kw)
