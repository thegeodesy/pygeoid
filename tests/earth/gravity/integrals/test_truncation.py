import pytest
import numpy as np

from pygeoid.earth.gravity.integrals.truncation import (
    molodensky_truncation_coefficients as Qn,
)
from pygeoid.earth.gravity.integrals.truncation import paul_coefficients


n = 60


def test_check_params():

    with pytest.raises(ValueError):
        Qn(0.5, 5, method="wrong_method")

    with pytest.raises(ValueError):
        Qn(190, 5)

    with pytest.raises(ValueError):
        Qn(90, -5)


def test_qn():
    """Test Molodensky truncation coefficients."""

    psi = np.linspace(0, 180, 19, endpoint=True)

    for psi0 in psi:
        # Hagiwara
        qn_hgwr = Qn(psi0, n, method="hagiwara")
        # Numerical
        qn_num = Qn(psi0, n, method="numerical")

        np.testing.assert_almost_equal(
            qn_hgwr, qn_num, 10, err_msg="Qn for psi = " + str(psi0) + " is failed!"
        )


def test_0_and_180():

    n = 100
    # all coeffs for psi=180 is zero
    np.testing.assert_array_equal(Qn(180, n), 0, 10)

    # coeffs for psi=0 is 2 / (n - 1)
    q = np.array([2 / (i - 1) if i > 1 else 0 for i in range(n + 1)])
    np.testing.assert_array_equal(Qn(0, n), q)

    # numbers from Paul (1983)
    np.testing.assert_almost_equal(Qn(60, 1), np.array([-0.7611, -0.8543]), 4)


def test_paul_coefficients():
    """Test Paul coefficients."""
    psi = np.linspace(0, 180, 3, endpoint=True)

    for psi0 in psi:
        # Paul
        rnk_paul = paul_coefficients(psi0, n, method="paul")

        # Numerical
        rnk_num = paul_coefficients(psi0, n, method="numerical")

        np.testing.assert_almost_equal(
            rnk_paul, rnk_num, 10, err_msg="Rnk for psi = " + str(psi0) + " is failed!"
        )


@pytest.mark.parametrize("options", [{}, {"epsabs": 1e-12}])
def test_paul_rectangular_integrals(options):
    # Integral from -1 to 1/2 of P_n(x)P_k(x), with P2=(3x²-1)/2.
    expected = np.array([[3 / 2, -3 / 8], [-3 / 8, 3 / 8], [-3 / 16, -21 / 128]])
    result = paul_coefficients(60, 2, 1, method="numerical", **options)
    np.testing.assert_allclose(result, expected, atol=2e-15, rtol=0)
    np.testing.assert_allclose(
        paul_coefficients(60, 1, 2), expected.T, atol=2e-15, rtol=0
    )


@pytest.mark.parametrize("function", [paul_coefficients, Qn])
def test_preserve_integrand_and_precision(function):
    angle = np.float32(0.01)
    np.testing.assert_array_equal(function(angle, 3), function(float(angle), 3))
    assert np.isfinite(function(angle, 3)).all()
    with pytest.raises(ValueError, match="method"):
        function(0, 3, method="unknown")
    with pytest.raises(ValueError, match="quadrature"):
        function(60, 3, method="numerical", weight="cos", wvar=1)
