from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GlobalGravityModel, ModelSource


def test_order():
    a = 6378137.0
    G = 4e14
    R = 7e6
    amp = -0.8 * u.m**2 / u.s**2
    k = 0.3
    model = GlobalGravityModel(
        name="S",
        body="Earth",
        frame="F",
        tide_system="tide-free",
        gm=G * u.m**3 / u.s**2,
        radius=R * u.m,
        coefficients=Harmonics([1, 0, 0, 1e-4, 0, 0], [0] * 6),
        errors={"formal": Harmonics([1e-7] * 6, [0] * 6)},
        source=ModelSource("x", "a" * 64),
    )
    zero = model.to_tide_system("zero-tide", amplitude=amp, k20=k)
    delta = k * amp.magnitude * R * (R / a) ** 2 / G
    assert zero.coefficients.cosine[3] - model.coefficients.cosine[3] == pytest.approx(
        delta, abs=2e-20
    )
    assert zero.source is model.source and zero.frame == model.frame
    np.testing.assert_array_equal(
        zero.errors["formal"].cosine, model.errors["formal"].cosine
    )
    np.testing.assert_allclose(
        zero.to_tide_system("tide-free", amplitude=amp, k20=k).coefficients.cosine,
        model.coefficients.cosine,
        rtol=0,
        atol=2e-20,
    )
    kw = dict(gm=G / 2 * u.m**3 / u.s**2, radius=R / 2 * u.m)
    # The tide increment is proportional to A R³/GM, whereas the existing
    # coefficient scales as 1/(GM R²). To reproduce correction at the initial
    # radius after rescaling, the effective amplitude needs (R_old/R_new)⁵.
    before = zero.with_reference(**kw)
    corrected = model.with_reference(**kw).to_tide_system(
        "zero-tide", amplitude=amp * 32, k20=k
    )
    np.testing.assert_allclose(
        before.coefficients.cosine,
        corrected.coefficients.cosine,
        rtol=2e-15,
        atol=2e-20,
    )
    wrong = model.with_reference(**kw).to_tide_system("zero-tide", amplitude=amp, k20=k)
    assert abs(wrong.coefficients.cosine[3] - before.coefficients.cosine[3]) > 1e-9
    for m, target in (
        (replace(model, tide_system=None), "zero-tide"),
        (model, "mean-tide"),
        (model.select(max_degree=1), "zero-tide"),
    ):
        with pytest.raises(ValueError):
            m.to_tide_system(target, amplitude=amp, k20=k)
