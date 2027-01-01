import math

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GlobalGravityModel
from pygeoid.models._gaussian_smoothing import GaussianFilter


def spec(length, definition="halftransfer", radius=None):
    return GaussianFilter(
        length=length, definition=definition, radius=radius, identity="synthetic G"
    )


@pytest.mark.parametrize("definition", ["6sigma", "halfresponse", "halftransfer"])
def test_length_equivalence_and_analytic_definitions(definition):
    phi = math.pi / 4
    n = np.array([0, 1, 4, 8, 12, 30])
    degree = spec(45 * u.deg, definition)
    radian = spec(phi * u.rad, definition)
    metric = spec((6000 * phi) * u.m, definition, radius=6 * u.km)
    shorter_radius = spec((6000 * phi) * u.m, definition, radius=3 * u.km)

    if definition == "6sigma":
        expected = np.exp(-((n * phi) ** 2) / 72)
        assert 6 * degree.sigma.m_as(u.rad) == pytest.approx(phi, rel=1e-15)
    elif definition == "halfresponse":
        # Spatial half response is a radial offset, not a full width.
        expected = np.exp(-((n * phi) ** 2) / (4 * math.log(2)))
        ratio = np.exp(-0.5 * (phi / degree.sigma.m_as(u.rad)) ** 2)
        assert ratio == pytest.approx(0.5, abs=2e-15, rel=0)
    else:
        # Half-transfer wavelength equals 2*pi/n; the exact half point
        # here is degree 8, not order 8, nor a spatial half response.
        expected = 2.0 ** (-((n * phi / (2 * math.pi)) ** 2))
        assert degree.transfer([8])[0] == pytest.approx(0.5, abs=2e-15, rel=0)

    for filter_spec in (degree, radian, metric):
        # The half-response exponent reaches about -200. Roundoff of
        # the exponent is amplified by exp, so compare in log space,
        # allowing eight binary64 epsilons relative to exponent size.
        actual = filter_spec.transfer(n)
        np.testing.assert_allclose(
            np.log(actual),
            np.log(expected),
            atol=8 * np.finfo(float).eps,
            rtol=8 * np.finfo(float).eps,
        )
        assert filter_spec.transfer([0])[0] == 1
    assert shorter_radius.transfer([8])[0] < metric.transfer([8])[0]


def test_service_spelling_is_adapted_only_at_boundary():
    adapter = GaussianFilter.from_icgem(
        length=45 * u.deg, flength_definition="halfitransfer", identity="synthetic G"
    )
    assert adapter.definition == "halftransfer"
    assert adapter.icgem_definition == "halfitransfer"
    assert adapter.transfer([8])[0] == pytest.approx(0.5, abs=2e-15, rel=0)
    for definition in ("6sigma", "halfresponse"):
        assert (
            GaussianFilter.from_icgem(
                length=1 * u.rad, flength_definition=definition, identity="test"
            ).icgem_definition
            == definition
        )
    with pytest.raises(ValueError, match="definition"):
        spec(1 * u.deg, "halfitransfer")
    with pytest.raises(ValueError, match="definition"):
        GaussianFilter.from_icgem(
            length=1 * u.deg, flength_definition="invented", identity="test"
        )


def _field(degree=8, *, first_degree=0, errors=True):
    c = np.zeros(harmonic_size(degree))
    s = np.zeros_like(c)
    for n in range(first_degree, degree + 1):
        for order in range(n + 1):
            i = harmonic_index(n, order)
            c[i] = (-1) ** order * (n + 1)
            if order:
                s[i] = -order
    h = Harmonics(c, s)
    uncertainty = Harmonics(np.abs(c) * 0.1, np.abs(s) * 0.1)
    m = GlobalGravityModel(
        name="Synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=h,
        first_degree=first_degree,
        errors={"formal": uncertainty} if errors else {},
    )
    return m, Harmonics(-c, s * -2)


@pytest.mark.parametrize("first_degree", [0, 2])
def test_transfer_applied_once_and_signed_modes(first_degree):
    model, mode = _field(first_degree=first_degree)
    filt = spec(45 * u.deg)
    result = filt.apply(model, complete=True, modes={"shared": mode}, previous=())
    n = np.arange(model.degree + 1)
    expected = 2.0 ** (-((n / 8) ** 2))
    packed = np.repeat(expected, n + 1)
    assert result.original is model
    assert result.history == (filt.identity,)
    assert result.length == filt.length
    assert result.definition == filt.definition
    assert result.radius is None
    assert result.sigma == filt.sigma
    assert result.filtered.first_degree == first_degree
    assert result.filtered.radius == model.radius
    assert result.filtered.gm == model.gm
    assert result.filtered.tide_system == model.tide_system
    assert result.filtered.frame == model.frame
    np.testing.assert_array_equal(result.degrees, n[first_degree:])
    np.testing.assert_allclose(result.weights, expected[first_degree:], rtol=2e-14)
    for attr in ("cosine", "sine"):
        original = getattr(model.coefficients, attr).copy()
        np.testing.assert_allclose(
            getattr(result.filtered.coefficients, attr),
            original * packed,
            rtol=2e-14,
            atol=0,
        )
        np.testing.assert_allclose(
            getattr(result.modes["shared"], attr),
            getattr(mode, attr) * packed,
            rtol=2e-14,
            atol=0,
        )
        np.testing.assert_allclose(
            getattr(result.filtered.errors["formal"], attr),
            getattr(model.errors["formal"], attr) * packed,
            rtol=2e-14,
            atol=0,
        )
        np.testing.assert_array_equal(getattr(model.coefficients, attr), original)
    # At degree 8 order 8 the known input has value 9; a second pass
    # would give 2.25 rather than the required 4.5.
    assert result.filtered.coefficients.cosine[-1] == pytest.approx(
        4.5, abs=1e-14, rel=0
    )
    assert set(result.filtered.errors) == {"formal"}
    assert tuple(result.modes) == ("shared",)
    with pytest.raises(ValueError, match="unfiltered"):
        filt.apply(
            result.filtered, complete=True, modes=result.modes, previous=result.history
        )
    # Even false-looking non-tuple inputs are not evidence of no filtering.
    with pytest.raises(ValueError, match="history"):
        filt.apply(model, complete=True, modes={}, previous="")
    with pytest.raises(ValueError):
        filt.apply(model, complete=False, modes={}, previous=())
    with pytest.raises(ValueError):
        filt.apply(
            model, complete=True, modes={"wrong": Harmonics([1], [0])}, previous=()
        )


def test_identity_zero_and_missing_errors():
    model, mode = _field(errors=False)
    result = spec(0 * u.m, radius=1 * u.m).apply(
        model, complete=True, modes={"signed": mode}, previous=()
    )
    np.testing.assert_array_equal(result.weights, np.ones(model.degree + 1))
    np.testing.assert_array_equal(
        result.filtered.coefficients.cosine, model.coefficients.cosine
    )
    np.testing.assert_array_equal(result.modes["signed"].sine, mode.sine)
    assert result.filtered.errors == {}
    assert result.history == ("synthetic G",)


@pytest.mark.parametrize(
    "length,radius",
    [
        (1, None),
        (1 * u.dimensionless, None),
        (-1 * u.deg, None),
        (np.nan * u.rad, None),
        (np.inf * u.m, 1 * u.m),
        ([1, 2] * u.deg, None),
        (1 * u.deg, 1 * u.m),
        (1 * u.m, None),
        (1 * u.m, 1),
        (1 * u.m, 0 * u.m),
        (1 * u.m, -1 * u.m),
        (1 * u.m, 1 * u.s),
        (1 * u.m, [1, 2] * u.m),
        ((1 + 2j) * u.rad, None),
    ],
)
def test_invalid_width_or_radius(length, radius):
    with pytest.raises((ValueError, TypeError)):
        spec(length, radius=radius)


def test_invalid_identity_and_degree_limit():
    with pytest.raises(ValueError, match="identity"):
        GaussianFilter(length=1 * u.deg, definition="6sigma", identity="")
    filt = spec(0 * u.deg)
    np.testing.assert_array_equal(filt.transfer([0, 2190]), [1, 1])
    for indices in ([-1], [2191], [1.5], np.ma.array([0, 1], mask=[0, 1])):
        with pytest.raises(ValueError):
            filt.transfer(indices)
