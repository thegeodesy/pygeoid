import numpy as np
import pytest
from thegeodesy import u

from pygeoid.bvp import (
    molodensky_truncation_coefficients as Qn,
)
from pygeoid.bvp import paul_coefficients

n = 60


def test_check_params():

    with pytest.raises(ValueError):
        Qn(0.5 * u.deg, 5, method="wrong_method")

    with pytest.raises(ValueError):
        Qn(190 * u.deg, 5)

    with pytest.raises(ValueError):
        Qn(90 * u.deg, -5)


def test_qn():
    """Test Molodensky truncation coefficients."""

    psi = np.linspace(0, 180, 19, endpoint=True)

    for psi0 in psi:
        # Hagiwara
        qn_hgwr = Qn(psi0 * u.deg, n, method="hagiwara")
        # Numerical
        qn_num = Qn(psi0 * u.deg, n, method="numerical")

        np.testing.assert_almost_equal(
            qn_hgwr, qn_num, 10, err_msg="Qn for psi = " + str(psi0) + " is failed!"
        )


def test_0_and_180():

    n = 100
    # all coeffs for psi=180 is zero
    np.testing.assert_array_equal(Qn(180 * u.deg, n), 0, 10)

    # coeffs for psi=0 is 2 / (n - 1)
    q = np.array([2 / (i - 1) if i > 1 else 0 for i in range(n + 1)])
    np.testing.assert_array_equal(Qn(0 * u.deg, n), q)

    # numbers from Paul (1983)
    np.testing.assert_almost_equal(Qn(60 * u.deg, 1), np.array([-0.7611, -0.8543]), 4)


def test_paul_coefficients():
    """Test Paul coefficients."""
    psi = np.linspace(0, 180, 3, endpoint=True)

    for psi0 in psi:
        # Paul
        rnk_paul = paul_coefficients(psi0 * u.deg, n, method="paul")

        # Numerical
        rnk_num = paul_coefficients(psi0 * u.deg, n, method="numerical")

        np.testing.assert_almost_equal(
            rnk_paul, rnk_num, 10, err_msg="Rnk for psi = " + str(psi0) + " is failed!"
        )


@pytest.mark.parametrize("options", [{}, {"epsabs": 1e-12}])
def test_paul_rectangular_integrals(options):
    # Integral from -1 to 1/2 of P_n(x)P_k(x), with P2=(3x²-1)/2.
    expected = np.array([[3 / 2, -3 / 8], [-3 / 8, 3 / 8], [-3 / 16, -21 / 128]])
    result = paul_coefficients(60 * u.deg, 2, 1, method="numerical", **options)
    np.testing.assert_allclose(result, expected, atol=2e-15, rtol=0)
    np.testing.assert_allclose(
        paul_coefficients(60 * u.deg, 1, 2), expected.T, atol=2e-15, rtol=0
    )


@pytest.mark.parametrize("function", [paul_coefficients, Qn])
def test_preserve_integrand_and_precision(function):
    angle = np.float32(0.01)
    np.testing.assert_array_equal(
        function(u.Quantity(angle, u.deg), 3), function(float(angle) * u.deg, 3)
    )
    assert np.isfinite(function(angle * u.deg, 3)).all()
    with pytest.raises(ValueError, match="method"):
        function(0 * u.deg, 3, method="unknown")
    with pytest.raises(ValueError, match="quadrature"):
        function(60 * u.deg, 3, method="numerical", weight="cos", wvar=1)


@pytest.mark.parametrize("function", [paul_coefficients, Qn])
def test_truncation_inputs(function):
    for degree in (-1, 0.5, True, np.bool_(False)):
        with pytest.raises(ValueError):
            function(30 * u.deg, degree)
    for angle in (0.3, [1] * u.deg, np.nan * u.rad, 181 * u.deg):
        with pytest.raises((TypeError, ValueError)):
            function(angle, 2)
    with pytest.raises(ArithmeticError):
        function(1 * u.deg, 24, method="numerical", limit=1)


def test_small_caps():
    # Integral of P1 over a tiny omitted cap is sin²(psi)/2.
    angle = 1e-8
    for psi in (angle, np.pi - angle):
        p = paul_coefficients(psi * u.rad, 3)
        np.testing.assert_allclose(p[0, 1], -(np.sin(psi) ** 2) / 2, rtol=3e-8)
    # S(psi) sin(psi) tends to 2 at coincidence. At the other endpoint
    # P_n alternates and the area tends to half the squared cap radius.
    np.testing.assert_allclose(Qn(angle * u.rad, 2)[:2], -2 * angle, rtol=2e-7)
    q = Qn((np.pi - angle) * u.rad, 3)
    expected = (1 + 3 * np.log(2)) * angle**2 / 2
    np.testing.assert_allclose(q, expected * np.array([1, -1, 1, -1]), rtol=1e-7)


def test_transition_to_recurrence():
    for psi in (0.00999, 0.01, 0.01001, np.pi - 0.01):
        np.testing.assert_allclose(
            Qn(psi * u.rad, 60),
            Qn(psi * u.rad, 60, method="numerical"),
            rtol=0,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            paul_coefficients(psi * u.rad, 5),
            paul_coefficients(psi * u.rad, 5, method="numerical"),
            rtol=0,
            atol=2e-14,
        )


def test_resolved_antipodal_area():
    psi = np.pi - 1e-14
    expected = (1 + 3 * np.log(2)) * (np.pi - psi) ** 2 / 2
    np.testing.assert_allclose(Qn(psi * u.rad, 0)[0], expected, rtol=3e-15)


@pytest.mark.parametrize(
    "method, options",
    [("paul", {}), ("numerical", {}), ("numerical", {"epsrel": 1e-10})],
)
def test_paul_antipodal_width(method, options):
    psi = np.nextafter(np.pi, 0)
    # P_n(-1) = (-1)^n. Relative corrections are O((pi-psi)^2),
    # below round-off here. Allow a few ulps for quadrature.
    area = (np.pi - psi) ** 2 / 2
    expected = area * np.array([[1, -1, 1], [-1, 1, -1]])

    result = paul_coefficients(psi * u.rad, 1, 2, method=method, **options)

    np.testing.assert_allclose(result, expected, atol=0, rtol=3e-15)


def test_paul_omitted_cap():
    psi = 1e-12
    # All products tend to +1 at coincidence, so even and odd
    # off-diagonal entries both lose the cap area to round-off accuracy.
    result = paul_coefficients(psi * u.rad, 2, 0)

    np.testing.assert_allclose(result[1:, 0], -(psi**2) / 2, atol=0, rtol=3e-15)


def test_quadrature_breakpoints(monkeypatch):
    from pygeoid.bvp import _truncation

    # Smooth integrals alone cannot detect a misplaced breakpoint.
    calls = []

    def record_points(provider):
        def integrate(*args, **kwargs):
            calls.append(kwargs["points"])
            return provider(*args, **kwargs)

        return integrate

    for name in ("legendre_moments", "legendre_product_integrals"):
        monkeypatch.setattr(
            _truncation, name, record_points(getattr(_truncation, name))
        )

    Qn(2 * u.rad, 2, method="numerical", points=[2.5])
    paul_coefficients(2 * u.rad, 2, method="numerical", points=[-0.75])

    np.testing.assert_array_equal(calls, [[np.pi - 2.5], [0.25]])
