import numpy as np
import pytest
from thegeodesy import u

from pygeoid.models._gaussian_width import _gaussian_width


@pytest.mark.parametrize(
    "definition,divisor",
    [
        ("6sigma", 6),
        ("halftransfer", np.pi * np.sqrt(2 / np.log(2))),
        ("halfresponse", np.sqrt(2 * np.log(2))),
    ],
)
def test_width(definition, divisor):
    n = np.array([0, 1, 10, 100])
    sigma, w = _gaussian_width(n, 0.1 * u.rad, definition=definition)
    assert sigma.m_as(u.rad) == pytest.approx(0.1 / divisor)
    np.testing.assert_allclose(w, np.exp(-0.5 * (n * 0.1 / divisor) ** 2), rtol=2e-15)
    np.testing.assert_allclose(
        _gaussian_width(n, (0.1 * u.rad).to(u.deg), definition=definition)[1], w
    )
    np.testing.assert_allclose(
        _gaussian_width(n, 600 * u.km, definition=definition, radius=6000 * u.km)[1], w
    )
    assert (
        _gaussian_width(n, 600 * u.km, definition=definition, radius=3000 * u.km)[1][1]
        < w[1]
    )
    np.testing.assert_array_equal(
        _gaussian_width(n, 0 * u.deg, definition=definition)[1], np.ones(4)
    )


def test_invalid_and_half():
    assert _gaussian_width([10], 2 * np.pi / 10 * u.rad, definition="halftransfer")[1][
        0
    ] == pytest.approx(0.5)
    sigma, _ = _gaussian_width([1], 0.1 * u.rad, definition="halfresponse")
    assert np.exp(-0.5 * (0.1 / sigma.m_as(u.rad)) ** 2) == pytest.approx(0.5)
    for length in (np.nan * u.rad, 1 * u.dimensionless, -1 * u.deg):
        with pytest.raises(ValueError):
            _gaussian_width([1], length, definition="6sigma")


def test_real_explicit_lengths():
    for length in ((1 + 2j) * u.m, u.Quantity(np.ma.masked, u.m)):
        with pytest.raises(ValueError):
            _gaussian_width([0, 1], length, definition="6sigma", radius=1 * u.m)
    with pytest.raises(ValueError):
        _gaussian_width([0, 1], 1 * u.m, definition="6sigma", radius=(1 + 2j) * u.m)
    with pytest.raises(ValueError):
        _gaussian_width(
            np.ma.array([0, 1], mask=[0, 1]), 1 * u.rad, definition="6sigma"
        )
