"""Degree selection acts on the complete published model."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy.numerics import Harmonics

from pygeoid import u
from pygeoid.models import GravityModel, ModelSource


@pytest.fixture
def model():
    return GravityModel(
        name="Lunar",
        body="Moon",
        frame="PA",
        gm=4902.8 * u.km**3 / u.s**2,
        radius=1738 * u.km,
        tide_system=None,
        coefficients=Harmonics([1, 2, -3, 4, 5, 6], [0, 0, 1, 0, -1, 2]),
        errors={"formal": Harmonics(1 + np.arange(6), [0, 0, 1, 0, 3, 2])},
        source=ModelSource("lunar.zip", "a" * 64, member="lunar.gfc"),
    )


def test_degree_zero_is_explicit(model):
    result = model.select(max_degree=0)
    assert result.degree == 0
    assert result.tide_system is None
    assert result.frame == "PA"
    assert result.source == model.source
    assert result.gm.m_as(u.m**3 / u.s**2) == pytest.approx(4.9028e12)
    assert result.radius.magnitude == 1738000.0
    np.testing.assert_array_equal(result.coefficients.cosine, [1])
    assert replace(result, coefficients=Harmonics([0], [0])).coefficients.cosine[0] == 0


def test_select_band(model):
    part = model.select(min_degree=np.int64(1), max_degree=1)
    assert part.first_degree == part.degree == 1
    np.testing.assert_array_equal(part.coefficients.cosine, [0, 2, -3])
    np.testing.assert_array_equal(part.errors["formal"].sine, [0, 0, 1])
    assert model.errors["formal"].cosine[0] == 1
    assert part.errors["formal"].cosine[0] == 0
    assert model.coefficients.cosine[0] == 1.0
    for kw in [dict(min_degree=0), dict(max_degree=2)]:
        with pytest.raises(ValueError):
            part.select(**kw)
    with pytest.raises(TypeError):
        part.select(max_degree=True)
    assert replace(model, tide_system="Zero Tide").tide_system == "zero-tide"


def test_declarations(model):
    for kw in [
        dict(errors={"formal": model.coefficients}),
        dict(errors={"unknown": model.coefficients}),
        dict(errors={"calibrated": Harmonics([0], [0])}),
        dict(radius=0 * u.km),
        dict(first_degree=1),
        dict(gm=np.inf * model.gm),
        dict(body=""),
        dict(frame=" "),
        dict(tide_system=""),
        dict(source="local"),
    ]:
        with pytest.raises((ValueError, TypeError)):
            replace(model, **kw)
    with pytest.raises(ValueError):
        ModelSource("source", "g" * 64)
    with pytest.raises(TypeError):
        model.errors["calibrated"] = model.coefficients


def test_scalar_conversion_stays_in_range(model):
    if np.finfo(np.longdouble).max > np.finfo(float).max:
        for exponent in [400, -400]:
            with pytest.raises(ValueError):
                replace(model, radius=np.longdouble(f"1e{exponent}") * u.m)
