"""Independent degree-one density controls with explicit physical units."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._density_expansion import DensityExpansion


def _field(**changes):
    return DensityExpansion(
        **(
            dict(
                coefficients=Harmonics([2.5, -0.1, 0.2], [0, 0, -0.3]),
                density_unit=u.g / u.cm**3,
                kind="volume",
                body="Synthetic",
                origin="centre of figure",
                frame="F",
                radius=2 * u.km,
                normalisation="4pi",
            )
            | changes
        )
    )


def _samples(field):
    return field.evaluate(
        [0, 0, 90, -90, 45] * u.deg,
        [0, 90, 31, -120, 0] * u.deg,
        ids=("east", "quadrature", "north", "south", "missing"),
        mask=[False, False, False, False, True],
        block_size=2,
    )


@pytest.mark.parametrize(
    "kind,unit,target,scale",
    [
        ("volume", u.g / u.cm**3, u.kg / u.m**3, 1000),
        ("surface", u.g / u.cm**2, u.kg / u.m**2, 10),
    ],
)
def test_degree_one_density_and_conversion(kind, unit, target, scale):
    model = _field(kind=kind, density_unit=unit)
    result = _samples(model)
    assert result.expansion is model
    assert (model.body, model.origin, model.frame) == (
        "Synthetic",
        "centre of figure",
        "F",
    )
    assert model.radius.m_as(u.m) == 2000
    assert model.normalisation == "4pi"
    assert model.density_unit == unit
    assert result.values.units == target
    assert result.ids == ("east", "quadrature", "north", "south", "missing")
    assert result.mask.tolist() == [False, False, False, False, True]
    assert np.isnan(result.values.magnitude[-1])
    # P10=sqrt(3)sin(phi), P11=sqrt(3)cos(phi), without phase.
    # Absolute 5e-12 of input units allows double precision trigonometry
    # and unit conversion, yet detects missing sqrt(3), sign or SI factor.
    expected = scale * (2.5 + np.sqrt(3) * np.array([0.2, -0.3, -0.1, 0.1]))
    np.testing.assert_allclose(
        result.values.m_as(target)[:4], expected, rtol=0, atol=scale * 5e-12
    )
    assert result.mean.m_as(target) == pytest.approx(scale * 2.5, abs=scale * 5e-12)

    converted = model.with_unit(target)
    assert converted.density_unit == target
    assert (converted.kind, converted.body, converted.origin, converted.frame) == (
        model.kind,
        model.body,
        model.origin,
        model.frame,
    )
    assert converted.radius == model.radius
    assert converted.normalisation == model.normalisation
    np.testing.assert_allclose(
        converted.coefficients.cosine,
        scale * model.coefficients.cosine,
        rtol=0,
        atol=scale * 5e-12,
    )
    np.testing.assert_allclose(
        converted.coefficients.sine,
        scale * model.coefficients.sine,
        rtol=0,
        atol=scale * 5e-12,
    )
    assert converted.coefficients.sine[0] == converted.coefficients.sine[1] == 0
    np.testing.assert_allclose(
        _samples(converted).values.m_as(target)[:4],
        expected,
        rtol=0,
        atol=scale * 5e-12,
    )


def test_signed_zero_mean_not_mass_or_gravity():
    model = _field(coefficients=Harmonics([0, 0, -1], [0, 0, 0]))
    other = _field(coefficients=model.coefficients, radius=3 * u.km)
    assert _samples(model).mean.magnitude == 0
    assert _samples(model).values.magnitude[0] < 0
    np.testing.assert_array_equal(
        _samples(model).values.magnitude, _samples(other).values.magnitude
    )


def test_refuse_incompatible_metadata_and_units():
    gravity = GravityModel(
        name="Synthetic",
        body="Synthetic",
        gm=1 * u.m**3 / u.s**2,
        radius=2 * u.km,
        tide_system=None,
        coefficients=Harmonics([1], [0]),
    )
    with pytest.raises(TypeError, match="not a gravity model"):
        _field(coefficients=gravity)
    for changes in (
        dict(density_unit=u.kg / u.m**2),
        dict(kind="surface"),
        dict(kind="mass"),
        dict(density_unit=u.m),
        dict(origin=""),
        dict(body=""),
        dict(frame=""),
        dict(normalisation="unnormalised"),
        dict(radius=0 * u.m),
    ):
        with pytest.raises(ValueError):
            _field(**changes)
    with pytest.raises(TypeError):
        _field(density_unit=1 * u.kg / u.m**3)
    with pytest.raises(ValueError):
        _field().with_unit(u.kg / u.m**2)
    with pytest.raises(ValueError):
        _field().evaluate([0] * u.deg, [0] * u.deg, ids=("x",), mask=[0], block_size=1)
