from dataclasses import replace
from math import sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._cross_spectrum import _cross_spectrum

COMMON = dict(
    min_degree=0,
    max_degree=2,
    gm=8 * u.m**3 / u.s**2,
    radius=2 * u.m,
    complete=(True, True),
)
LEFT = [2, 0, -2]
RIGHT = [0.5, 3, 3]


def _models():
    # Reference factors to the common GM/R are [1/2, 1, 2] and [2, 1, 1/2].
    conventions = dict(body="Earth", frame="F", tide_system="zero-tide")
    a = GravityModel(
        name="A",
        gm=4 * u.m**3 / u.s**2,
        radius=4 * u.m,
        **conventions,
        coefficients=Harmonics([2, 1, 2, 0.5, -1, 1.5], [0, 0, 3, 0, 2, -2.5]),
    )
    b = GravityModel(
        name="B",
        gm=16 * u.m**3 / u.s**2,
        radius=1 * u.m,
        **conventions,
        coefficients=Harmonics([1, -1, 4, 4, -2, 2], [0, 0, -2, 0, 6, -4]),
    )
    return a, b


def _compare(a, b, **kwargs):
    return _cross_spectrum(
        a, b, **(COMMON | dict(left_factors=LEFT, right_factors=RIGHT) | kwargs)
    )


def test_hand_derived_cross_power_and_coherence():
    a, b = _models()
    left, right = np.array(LEFT), np.array(RIGHT)
    result = _compare(a, b, left_factors=left, right_factors=right)
    # Independent aligned degree-two rows [1,-2,3,4,-5], [2,-1,1,3,-2]:
    # marginal powers 55, 19; dot = 2+2+3+12+10 = 29.
    # Apply -2 and +3: marginal powers 220, 171 and signed cross = -174.
    # Degree one is extinguished only in the left operand; degree zero stays.
    np.testing.assert_array_equal(result.degree, [0, 1, 2])
    np.testing.assert_allclose(result.left_power, [4, 0, 220], rtol=3e-15, atol=0)
    np.testing.assert_allclose(result.right_power, [1, 189, 171], rtol=3e-15, atol=0)
    np.testing.assert_allclose(result.cross, [2, 0, -174], rtol=3e-15, atol=0)
    np.testing.assert_allclose(
        result.correlation, [1, np.nan, -29 / sqrt(1045)], rtol=3e-15, atol=0
    )
    np.testing.assert_allclose(
        result.coherence, [1, np.nan, 841 / 1045], rtol=3e-15, atol=0
    )
    np.testing.assert_array_equal(result.left_factors, LEFT)
    np.testing.assert_array_equal(result.right_factors, RIGHT)
    left[:] = 8
    right[:] = 9
    np.testing.assert_array_equal(result.left_factors, LEFT)
    np.testing.assert_array_equal(result.right_factors, RIGHT)
    assert all(not x.flags.writeable for x in result)
    assert a.gm == 4 * u.m**3 / u.s**2 and b.radius == 1 * u.m
    np.testing.assert_array_equal(a.coefficients.cosine, [2, 1, 2, 0.5, -1, 1.5])

    swapped = _compare(b, a, left_factors=RIGHT, right_factors=LEFT)
    np.testing.assert_allclose(swapped.cross, result.cross)
    np.testing.assert_allclose(swapped.coherence, result.coherence)
    np.testing.assert_allclose(swapped.left_power, result.right_power)


def test_applied_subband_and_orthogonal_or_null_distinction():
    a, b = _models()
    sub = _compare(
        a, b, min_degree=1, max_degree=2, left_factors=LEFT[1:], right_factors=RIGHT[1:]
    )
    np.testing.assert_array_equal(sub.degree, [1, 2])
    np.testing.assert_allclose(sub.cross, [0, -174])
    np.testing.assert_array_equal(sub.left_factors, [0, -2])
    # A nonzero orthogonal pair has zero coherence, unlike a zero denominator.
    a = replace(a, coefficients=Harmonics([0, 1, 0], [0, 0, 0]))
    b = replace(b, coefficients=Harmonics([0, 0, 1], [0, 0, 0]))
    out = _compare(a, b, max_degree=1, left_factors=[1, 2], right_factors=[1, -3])
    assert np.isnan(out.coherence[0])
    assert out.cross[1] == 0 and out.coherence[1] == 0 and out.correlation[1] == 0
    assert out.left_power[1] > 0 and out.right_power[1] > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"complete": (True, None)},
        {"complete": (False, True)},
        {"min_degree": -1},
        {"max_degree": 3},
        {"left_factors": [1, 2]},
        {"left_factors": [1, 2, np.nan]},
        {"right_factors": [1, 2, np.inf]},
        {"right_factors": np.ma.array([1, 2, 3], mask=[False, True, False])},
        {"left_factors": [1, 2, 3] * u.m},
        {"right_factors": [True, False, True]},
    ],
)
def test_invalid_support_band_or_transfer(kwargs):
    a, b = _models()
    with pytest.raises(ValueError):
        _compare(a, b, **kwargs)


def test_unknown_source_support_and_conventions_even_with_zero_transfer():
    a, b = _models()
    unknown = replace(
        b, source=ModelSource("missing", "0" * 64, notes=("Omitted degree 1",))
    )
    for invalid in (
        unknown,
        replace(b, frame=None),
        replace(b, tide_system="mean-tide"),
    ):
        with pytest.raises(ValueError):
            _compare(a, invalid, right_factors=[0, 0, 0])
