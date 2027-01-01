from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel
from pygeoid.models._band_filter import _band_filter, _DegreeCut

VERSION = "icgem-barthelmes-eq6-v1"


def fixture_series(degree):
    c = np.arange(1, harmonic_size(degree) + 1, dtype=float)
    s = -c.copy()
    for n in range(degree + 1):
        s[harmonic_index(n, 0)] = 0
    return Harmonics(c, s)


@pytest.fixture
def control():
    h = fixture_series(7)
    errors = Harmonics(np.abs(h.cosine), np.abs(h.sine))
    model = GravityModel(
        name="Test",
        body="Earth",
        tide_system="zero-tide",
        frame="F",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=h,
        errors={
            "formal": errors,
            "calibrated": Harmonics(2 * errors.cosine, 2 * errors.sine),
        },
    ).select(min_degree=1, max_degree=7)
    mode = Harmonics(-model.coefficients.cosine, -model.coefficients.sine)
    return model, mode


@pytest.mark.parametrize("width", [0, 4])
def test_cut_signed_transfer(control, width):
    model, mode = control
    cut = _DegreeCut(2, width, VERSION)
    out = cut.apply(model, responses={"origin": mode}, complete=True)
    expected = []
    for n in range(1, 8):
        if n <= 2:
            value = 1
        elif not width or n >= 2 + width:
            value = 0
        else:
            # Independent expanded rational form of Barthelmes equation (6).
            x = Fraction(n - 2, width)
            value = x**4 - 2 * x**2 + 1
        expected.append(float(value))
    assert out.specification is cut and out.specification.version == VERSION
    np.testing.assert_array_equal(out.degrees, np.arange(1, 8))
    np.testing.assert_array_equal(out.weights, expected)
    np.testing.assert_array_equal(
        _band_filter(model, cutoff=2, transition_width=width, complete=True)[1],
        expected,
    )
    assert out.model.degree == 7 and out.model.first_degree == 1
    assert out.model.gm == model.gm and out.model.radius == model.radius
    assert out.model.frame == model.frame and out.model.tide_system == model.tide_system
    factor = np.concatenate(([0], np.repeat(expected, np.arange(2, 9))))
    for channel in ("cosine", "sine"):
        np.testing.assert_array_equal(
            getattr(out.model.coefficients, channel),
            factor * getattr(model.coefficients, channel),
        )
        np.testing.assert_array_equal(
            getattr(out.responses["origin"], channel), factor * getattr(mode, channel)
        )
        for name in model.errors:
            np.testing.assert_array_equal(
                getattr(out.model.errors[name], channel),
                factor * getattr(model.errors[name], channel),
            )
    assert out.responses["origin"].cosine[harmonic_index(2, 0)] < 0
    assert not out.weights.flags.writeable


def test_declared_support_and_version(control):
    model, mode = control
    for args in ((2, -1, VERSION), (False, 1, VERSION), (2, 0, "default")):
        with pytest.raises(ValueError):
            _DegreeCut(*args)
    for cutoff, width in ((0, 0), (2, 6), (8, 0)):
        with pytest.raises(ValueError):
            _DegreeCut(cutoff, width, VERSION).apply(model, responses={}, complete=True)
    cut = _DegreeCut(2, 4, VERSION)
    with pytest.raises(ValueError, match="complete"):
        cut.apply(model, responses={}, complete=False)
    with pytest.raises(ValueError, match="below first degree"):
        cut.apply(model, responses={"bad": fixture_series(7)}, complete=True)
    with pytest.raises(ValueError, match="model support"):
        cut.apply(model, responses={"bad": fixture_series(6)}, complete=True)
    assert _DegreeCut(2190, 0, VERSION).cutoff == 2190
    with pytest.raises(ValueError):
        _DegreeCut(2190, 1, VERSION)
    assert (
        cut.apply(
            replace(model, errors={}), responses={"origin": mode}, complete=True
        ).model.errors
        == {}
    )
