from dataclasses import replace
from datetime import datetime

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io._monthly_coverage import _MonthlyRecord
from pygeoid.io._monthly_replacement import _monthly_replacement
from pygeoid.models import GlobalGravityModel, ModelSource


def test_replace():
    lo = datetime(2024, 1, 1)
    hi = datetime(2024, 2, 1)
    t = datetime(2024, 1, 15)
    r = _MonthlyRecord("C", "R", (2024, 1), "v1", lo, hi, t, "x", "a" * 64)
    m = GlobalGravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0, 0, 0, 0], [0] * 6),
        source=ModelSource("x", "a" * 64),
    )
    kw = dict(
        month=(2024, 1),
        correction_centre="C",
        correction_start=lo,
        correction_end=hi,
        correction_frame="F",
        correction_source=ModelSource("c", "b" * 64),
        value=2e-6,
        errors={},
        normalisation="fully_normalized",
        tide_system="zero-tide",
        gm=m.gm,
        radius=m.radius,
        correction_release="R",
        centre="C",
        release="R",
        first=(2024, 1),
        last=(2024, 1),
        pins={},
    )
    selected, out = _monthly_replacement([r], {r: m}, **kw)
    assert selected == r and out.coefficients.cosine[3] == 2e-6
    assert out.source.sha256 == m.source.sha256
    with pytest.raises(ValueError):
        _monthly_replacement([r], {r: out}, **kw)
    for change in (
        {"correction_start": t},
        {"correction_end": datetime(2024, 1, 16)},
        {"correction_release": "S"},
        {"correction_frame": "B"},
    ):
        with pytest.raises(ValueError):
            _monthly_replacement([r], {r: m}, **(kw | change))

    channels = {"formal": 1e-8, "calibrated": 3e-8}
    model = replace(m, errors={k: Harmonics([0] * 6, [0] * 6) for k in channels})
    with pytest.raises(ValueError):
        _monthly_replacement([r], {r: model}, **kw)
    _, corrected = _monthly_replacement([r], {r: model}, **(kw | {"errors": channels}))
    for key, sigma in channels.items():
        assert corrected.errors[key].cosine[3] == sigma
        assert model.errors[key].cosine[3] == 0
