import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation import SpectralUncertainty
from pygeoid.models import GravityModel


def _field(c):
    return GravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics(c, [0, 0, 0]),
    )


def test_signed_covariance():
    a, b = _field([2, 3, 0]), _field([1, 1, 0])
    x, y, z = (Harmonics(v, [0, 0, 0]) for v in ([1, -1, 0], [1, 1, 0], [0, 0, 0]))
    cov = np.array([[1, 0.5], [0.5, 2]])
    r = SpectralUncertainty(
        a,
        b,
        [x, y, z],
        [z, z, z],
        mode_ids=["a", "b", "c"],
        complete=True,
        formal=np.pad(cov, ((0, 1), (0, 1))),
        calibrated=np.eye(3),
    )
    # Independent analytic Jacobians: d=[1,2], signed perturbations
    # [[1,1,0],[-1,1,0]], derivative of squared norm is 2*d*perturbation.
    j = np.array([[2, 2, 0], [-4, 4, 0]])
    jc = np.array([[2, 2, 0], [-2, 6, 0]])
    for result, c in (
        (r.formal, np.pad(cov, ((0, 1), (0, 1)))),
        (r.calibrated, np.eye(3)),
    ):
        for key, jac in (
            ("power", j),
            ("amplitude", j / np.array([[2], [4]])),
            ("cumulative_power", jc),
            ("cumulative_amplitude", jc / np.array([[2], [2 * np.sqrt(5)]])),
        ):
            np.testing.assert_allclose(result[key + "_response"], jac, atol=1e-14)
            np.testing.assert_allclose(
                result[key + "_covariance"], jac @ c @ jac.T, atol=1e-12, rtol=1e-14
            )
    cancel = SpectralUncertainty(
        a, b, [x], [x], mode_ids=["shared"], complete=True, formal=[[1]]
    )
    np.testing.assert_array_equal(
        cancel.formal["cumulative_power_covariance"], np.zeros((2, 2))
    )
    assert cancel.calibrated is None


def test_zero_and_explicit_assumptions():
    a = _field([1, 3, 0])
    b = _field([1, 1, 0])
    x, z = Harmonics([1, 1, 0], [0, 0, 0]), Harmonics([0, 0, 0], [0, 0, 0])
    kwargs = dict(mode_ids=["a"], complete=True)
    r = SpectralUncertainty(a, b, [x], [z], **kwargs, formal=[[1]]).formal
    np.testing.assert_array_equal(r["amplitude_undefined"], [True, False])
    np.testing.assert_array_equal(r["cumulative_amplitude_undefined"], [True, False])
    np.testing.assert_array_equal(r["power_response"], [[0], [4]])
    assert np.isnan(r["amplitude_covariance"][0]).all()
    assert r["cumulative_amplitude_covariance"][1, 1] == 1
    for cov in ([[-1]], [[np.nan]], [[1, 0], [0, 1]]):
        with pytest.raises(ValueError):
            SpectralUncertainty(a, b, [x], [z], **kwargs, formal=cov)
    with pytest.raises(ValueError):
        SpectralUncertainty(a, b, [x], [z], **kwargs)
    with pytest.raises(ValueError):
        SpectralUncertainty(
            a, b, [x], [z], mode_ids=["a"], complete=False, formal=[[1]]
        )


def test_signed_response_cancellation_and_support():
    from dataclasses import replace

    a = replace(_field([1, 1, 1]), coefficients=Harmonics([1, 1, 1], [0, 0, 1]))
    b = _field([0, 0, 0])
    mode = Harmonics([0, 1e16, 1], [0, 0, -1e16])
    kw = dict(mode_ids=["one"], formal=[[1]], complete=True)
    result = SpectralUncertainty(a, b, [mode], [b.coefficients], **kw)
    # The unit term between opposite responses must survive cancellation.
    np.testing.assert_array_equal(result.formal["power_response"], [[0], [2]])
    np.testing.assert_array_equal(result.formal["power_variance"], [0, 4])
    with pytest.raises(ValueError):
        SpectralUncertainty(
            a.select(min_degree=1),
            b.select(min_degree=1),
            [a.coefficients],
            [b.coefficients],
            **kw,
        )
    with pytest.raises(ValueError):
        SpectralUncertainty(a, b, [mode], [b.coefficients], **(kw | dict(mode_ids="A")))

    a = replace(a, coefficients=Harmonics([1] * 6, [0] * 6))
    b = replace(b, coefficients=Harmonics([0] * 6, [0] * 6))
    mode = Harmonics([1e16, 1, 0, -1e16, 0, 0], [0] * 6)
    result = SpectralUncertainty(a, b, [mode], [b.coefficients], **kw)
    assert result.formal["cumulative_power_response"][-1, 0] == 2
