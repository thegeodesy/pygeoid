from itertools import product

import numpy as np
import pytest

from pygeoid.estimation._spectrum_responses import _spectrum_responses


def test_signed():
    d = np.array([2.0, -3.0, 4.0])
    left = np.array([[2.0, 3.0], [0.0, 2.0], [3.0, 0.0]])
    reference = np.ones((3, 2))
    a = left - reference
    cov = np.array([[2.0, 1.0], [1.0, 3.0]])
    n = [0, 1, 1]
    r = _spectrum_responses(d, n, a, cov)
    jac = np.array([[4.0, 8.0], [22.0, -14.0]])
    np.testing.assert_array_equal(r["power"], [4, 25])
    np.testing.assert_array_equal(r["power_response"], jac)
    dense = jac @ cov @ jac.T
    # Allow rounding in the 2 × 2 covariance factorisation and projection.
    np.testing.assert_allclose(r["power_variance"], np.diag(dense), rtol=4e-15)
    np.testing.assert_allclose(
        r["cumulative_power_variance"], [dense[0, 0], dense.sum()], rtol=4e-15
    )
    latent = np.array([[1, 1, 0, 0], [1, 0, 1, 1]])
    draws = np.array(list(product((-1, 1), repeat=4))) @ latent.T
    linear = draws @ jac.T
    np.testing.assert_allclose(
        np.mean(linear**2, axis=0), r["power_variance"], rtol=4e-15
    )
    np.testing.assert_allclose(
        np.mean(np.cumsum(linear, axis=1) ** 2, axis=0),
        r["cumulative_power_variance"],
        rtol=4e-15,
    )
    np.testing.assert_allclose(
        r["amplitude_response"], jac / (2 * np.sqrt([4, 25])[:, None])
    )
    eps = 1e-5
    for j in range(2):

        def powers(x):
            return np.array([x[0] ** 2, x[1:] @ x[1:]])

        fd = (powers(d + eps * a[:, j]) - powers(d - eps * a[:, j])) / (2 * eps)
        np.testing.assert_allclose(fd, jac[:, j], atol=1e-8)


def test_invalid():
    with pytest.raises(ValueError, match="Singular"):
        _spectrum_responses([0.0], [0], [[1.0]], [[1.0]])
    with pytest.raises(ValueError):
        _spectrum_responses([1.0], [0], None, [[1.0]])


@pytest.mark.parametrize(
    "responses,covariance",
    [
        (np.empty((1, 0)), np.empty((0, 0))),
        ([[1, 0]], np.diag([-1.0, 1e20])),
        (np.ma.array([[1.0]], mask=True), [[1.0]]),
        (np.array([[1j]]), [[1.0]]),
        ([[1e250]], [[1.0]]),
    ],
)
def test_no_missing_or_unrepresentable_variance(responses, covariance):
    with pytest.raises(ValueError):
        _spectrum_responses([1], [0], responses, covariance)


def test_shared_reference_cancellation():
    result = _spectrum_responses([2, 3], [1, 2], [[1, -1], [3, -3]], np.ones((2, 2)))
    np.testing.assert_array_equal(result["cumulative_power_variance"], [0, 0])
