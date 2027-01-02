from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation._transfer_modes import (
    _gaussian_transfer_response,
    _transfer_modes,
)
from pygeoid.models import GravityModel
from pygeoid.models._gaussian_smoothing import GaussianFilter


@pytest.mark.parametrize("definition", ["6sigma", "halftransfer", "halfresponse"])
def test_directional_transfer_independent_perturbations(definition):
    # High degree includes both the steep transfer and a saturated tail.
    n = np.array([0, 1, 15, 200, 700, 2190])
    g = GaussianFilter(
        length=20 * u.km, radius=6371 * u.km, definition=definition, identity="test"
    )
    dl, dr = 12 * u.km, -320 * u.km
    analytic = _gaussian_transfer_response(g, n, dl, dr)
    errors = []
    for step in (0.004, 0.002, 0.001, 0.0005):
        a = replace(g, length=g.length + step * dl, radius=g.radius + step * dr)
        b = replace(g, length=g.length - step * dl, radius=g.radius - step * dr)
        finite = (a.transfer(n) - b.transfer(n)) / (2 * step)
        errors.append(np.max(np.abs(finite - analytic)))
    # Central differences have O(h²) truncation error; at h=5e-4,
    # a smooth Gaussian transfer with order-unity directional changes
    # should agree at sub-micro absolute scale, with quartering errors.
    assert errors[-1] < 3e-7
    assert all(
        next_error < 0.30 * error for error, next_error in zip(errors, errors[1:])
    )
    assert analytic[0] == 0
    assert np.all(np.isfinite(analytic))
    assert analytic[-1] < 0
    np.testing.assert_array_equal(
        _gaussian_transfer_response(g, n, g.length, g.radius), np.zeros(len(n))
    )
    # An angular width has the same transfer and width sensitivity when
    # the nominal radius is fixed.
    angular = replace(g, length=(20 / 6371) * u.rad, radius=None)
    np.testing.assert_allclose(
        _gaussian_transfer_response(angular, n, (12 / 6371) * u.rad, None),
        _gaussian_transfer_response(g, n, dl, 0 * u.m),
        atol=1e-15,
        rtol=3e-14,
    )


def test_high_degree_halftransfer_and_saturation():
    n = 2190
    radius = 6371 * u.km
    length = 2 * np.pi / n * radius
    g = GaussianFilter(
        length=length, radius=radius, definition="halftransfer", identity="high"
    )
    # x² = 2 log(2) at half transfer. A +1 fractional width change
    # gives -log(2); a +1 fractional radius change has opposite sign.
    assert _gaussian_transfer_response(g, [n], length, 0 * u.km)[0] == pytest.approx(
        -np.log(2), abs=2e-15
    )
    assert _gaussian_transfer_response(g, [n], 0 * u.km, radius)[0] == pytest.approx(
        np.log(2), abs=2e-15
    )
    zero = replace(g, length=0 * u.km)
    saturated = replace(g, length=1e100 * u.km)
    for f in (zero, saturated):
        np.testing.assert_array_equal(
            _gaussian_transfer_response(f, [0, n], length, radius), [0, 0]
        )


def _model(c, s):
    return GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=6371 * u.km,
        coefficients=Harmonics(c, s),
    )


def test_product_rule_before_difference():
    a = _model([7, 3, 2, 4, 1, -2], [0, 0, 1, 0, -1, 2])
    b = replace(
        a, name="B", coefficients=Harmonics([7, 1, -1, 2, 2, 1], [0, 0, -2, 0, 1, 0])
    )
    m = Harmonics([5, 2, -1, 1, 2, 1], [0, 0, 1, 0, -1, 2])
    q = Harmonics([3, 1, 0, -2, 1, 0], [0, 0, 2, 0, 1, 0])
    g = GaussianFilter(
        length=4000 * u.km,
        radius=6371 * u.km,
        definition="halfresponse",
        identity="common",
    )
    dl, dr = 1200 * u.km, -500 * u.km
    kw = dict(
        gaussian=g,
        paired_modes={"common": (m, q), "fixed": (m, q)},
        parameter_modes={"common": (dl, dr)},
        complete=(True, True),
        previous=((), ()),
    )
    result = _transfer_modes(a, b, **kw)
    # Independent product of perturbed transfer and perturbed coefficients
    # in the native triangular packing; no derivative formula involved.
    for channel in ("cosine", "sine"):
        ac, bc = getattr(a.coefficients, channel), getattr(b.coefficients, channel)
        mc, qc = getattr(m, channel), getattr(q, channel)
        expected = np.repeat(g.transfer([0, 1, 2]), [1, 2, 3]) * (mc - qc)
        np.testing.assert_allclose(
            getattr(result.responses["fixed"], channel), expected, atol=2e-15, rtol=0
        )
        estimates = []
        for h in (0.004, 0.002, 0.001, 0.0005):

            def value(t):
                trial = replace(g, length=g.length + t * dl, radius=g.radius + t * dr)
                w = np.repeat(trial.transfer([0, 1, 2]), [1, 2, 3])
                return w * (ac + t * mc) - w * (bc + t * qc)

            derivative = (value(h) - value(-h)) / (2 * h)
            estimates.append(
                np.max(
                    np.abs(derivative - getattr(result.responses["common"], channel))
                )
            )
        assert estimates[-1] < 3e-7
        assert all(v < 0.30 * k for k, v in zip(estimates, estimates[1:]))
    # Degree-zero transfer response is exactly zero; only measured
    # coefficient response remains, despite a nonzero nominal constant.
    assert result.residual.coefficients.cosine[0] == 0
    assert result.responses["common"].cosine[0] == 2
    identical = _transfer_modes(
        a, a, **(kw | {"paired_modes": {"common": (m, m), "fixed": (q, q)}})
    )
    for mode in identical.responses.values():
        np.testing.assert_array_equal(mode.cosine, 0)
        np.testing.assert_array_equal(mode.sine, 0)
    np.testing.assert_array_equal(identical.residual.coefficients.cosine, 0)
    assert not result.residual.errors
    with pytest.raises(ValueError):
        _transfer_modes(a, b, **(kw | {"parameter_modes": {"unknown": (dl, dr)}}))
    with pytest.raises(ValueError):
        _transfer_modes(a, b, **(kw | {"previous": (("already",), ())}))
    with pytest.raises(ValueError):
        _transfer_modes(a, replace(b, frame="wrong"), **kw)


def test_invalid_parameter_directions():
    g = GaussianFilter(length=2 * u.deg, definition="6sigma", identity="angular")
    with pytest.raises(ValueError):
        _gaussian_transfer_response(g, [0, 1], 2 * u.deg, 1 * u.m)
    for invalid in (
        np.nan * u.deg,
        [1, 2] * u.deg,
        (1 + 2j) * u.deg,
        1 * u.dimensionless,
    ):
        with pytest.raises(ValueError):
            _gaussian_transfer_response(g, [1], invalid, None)
    with pytest.raises(TypeError):
        _gaussian_transfer_response(g, [1], 1, None)
    with pytest.raises(ValueError):
        _gaussian_transfer_response(g, [2191], 1 * u.deg, None)


def test_constant_coefficient_unchanged_by_parameter_mode():
    a, b = _model([7], [0]), _model([3], [0])
    zero = Harmonics([0], [0])
    g = GaussianFilter(length=1 * u.rad, identity="angular", definition="6sigma")
    result = _transfer_modes(
        a,
        b,
        gaussian=g,
        paired_modes={"width": (zero, zero)},
        parameter_modes={"width": (0.1 * u.rad, None)},
        complete=(True, True),
        previous=((), ()),
    )
    np.testing.assert_array_equal(result.residual.coefficients.cosine, [4])
    np.testing.assert_array_equal(result.responses["width"].cosine, [0])
    np.testing.assert_array_equal(result.weight_responses["width"], [0])


@pytest.mark.parametrize("shared_measurement", [True, False])
def test_small_response_survives_shared_source_cancellation(shared_measurement):
    # At degree one T = exp(-1/2), and dT = -T for a unit fractional
    # width change. The larger term cancels identically between fields.
    large = 2.0**60
    left, right = (1, 0) if shared_measurement else (large, large)
    first, second = (large, large) if shared_measurement else (1, 0)
    zero = [0, 0, 0]
    gaussian = GaussianFilter(length=6 * u.rad, definition="6sigma", identity="F")
    result = _transfer_modes(
        _model([1, left, 0], zero),
        _model([1, right, 0], zero),
        gaussian=gaussian,
        paired_modes={
            "common": (Harmonics([0, first, 0], zero), Harmonics([0, second, 0], zero))
        },
        parameter_modes={"common": (6 * u.rad, None)},
        complete=(True, True),
        previous=((), ()),
    )

    expected = (-1 if shared_measurement else 1) * np.exp(-0.5)
    assert result.responses["common"].cosine[1] == pytest.approx(
        expected, rel=4 * np.finfo(float).eps, abs=0
    )
