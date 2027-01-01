from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.estimation import SpectralUncertainty
from pygeoid.models import GlobalGravityModel

GM = u.m**3 / u.s**2
DEGREES = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3])
IDS = ("shared datum", "opposite calibration", "second calibration")
# Independent unit-variance signed latent sources; source amplitudes are
# dimensionless and may be correlated. No marginal coefficient errors
# are assumed to provide independent coefficient noise.
FACTOR = np.array([[1, 0, 0], [1, 1, 0], [0, -1, 1]])
COV = FACTOR @ FACTOR.T


def _harmonics(c, s=None):
    return Harmonics(c, np.zeros(10) if s is None else s)


def _model(c, s):
    return GlobalGravityModel(
        name="synthetic",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * GM,
        radius=2 * u.m,
        coefficients=_harmonics(c, s),
    )


def _channels(model):
    h = model.coefficients
    return np.array([h.cosine, h.sine])


def _direct_power(left, right, left_modes, right_modes, amplitudes, first):
    # Perturb the two fields separately, using the same signed source
    # amplitudes. Evaluate powers directly, not via a spectral Jacobian.
    a = left + np.einsum("i,ijk->jk", amplitudes, left_modes)
    b = right + np.einsum("i,ijk->jk", amplitudes, right_modes)
    return np.array([np.sum((a - b)[:, DEGREES == n] ** 2) for n in range(first, 4)])


def test_common_reference_scaling_and_correlated_power_covariance():
    left = _model([2, 3, -1, 1, 0, 1, 2, 0, -1, 1], [0, 0, 2, 0, 0, 1, 0, 0, 2, 0])
    right = _model([1, 1, -1, 1, 0, 1, 1, 0, -2, 1], [0, 0, 1, 0, 0, 1, 0, 0, 1, 0])
    datum = _harmonics([1] * 10)
    calibration = _harmonics([0, 1, 0, 2, 0, 0, -1, 0, 0, 0])
    opposite = _harmonics(-calibration.cosine)
    second = _harmonics([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, -1, 0, 0, 0, 0, 0, 2, 0])
    zero = _harmonics([0] * 10)
    am, bm = (datum, calibration, second), (datum, opposite, zero)

    # Treat each perturbation as a signed coefficient field with the same
    # expansion reference, transform it exactly as the nominal fields,
    # then retain the same degree band. Do not rescale standard deviations
    # independently of their signed source columns.
    def configure(model, gm, radius, first):
        return model.with_reference(gm=gm, radius=radius).select(min_degree=first)

    def compute(gm, radius, first):
        a, b = (configure(m, gm, radius, first) for m in (left, right))
        aa, bb = (
            [configure(replace(m, coefficients=h), gm, radius, first) for h in modes]
            for m, modes in ((left, am), (right, bm))
        )
        result = SpectralUncertainty(
            a,
            b,
            [m.coefficients for m in aa],
            [m.coefficients for m in bb],
            mode_ids=IDS,
            complete=True,
            formal=COV,
        )
        assert result.mode_ids == IDS and result.calibrated is None
        p = result.formal
        np.testing.assert_array_equal(p["degree"], np.arange(first, 4))
        arrays = (
            _channels(a),
            _channels(b),
            np.array([_channels(m) for m in aa]),
            np.array([_channels(m) for m in bb]),
        )

        def direct(z):
            return _direct_power(*arrays, z, first)

        # Binary-exact perturbation and integer coefficients in this test
        # give exact central differences for the quadratic power.
        eps = 1 / 8
        expected_power = direct(np.zeros(3))
        jac = np.column_stack(
            [(direct(eps * z) - direct(-eps * z)) / (2 * eps) for z in np.eye(3)]
        )
        np.testing.assert_allclose(p["power"], expected_power, rtol=2e-15, atol=0)
        np.testing.assert_array_equal(p["power_response"], jac)
        np.testing.assert_array_equal(p["power_response"][:, 0], 0)
        # Independent exhaustive signed latent perturbations. Central
        # contrasts remove the quadratic term, leaving exactly the
        # first-order response; population covariance retains cross-degree
        # and cross-source signs without assuming independent powers.
        draws = np.array(list(product((-1, 1), repeat=3))) @ FACTOR.T
        responses = np.array(
            [(direct(eps * z) - direct(-eps * z)) / (2 * eps) for z in draws]
        )
        cumulative = np.cumsum(responses, axis=1)
        for key, sample in (("power", responses), ("cumulative_power", cumulative)):
            expected_cov = sample.T @ sample / len(sample)
            np.testing.assert_allclose(
                p[key + "_covariance"],
                expected_cov,
                rtol=5e-14,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                p[key + "_variance"],
                np.diag(expected_cov),
                rtol=5e-14,
                atol=1e-10,
            )
        np.testing.assert_array_equal(
            p["cumulative_power_response"], np.cumsum(jac, axis=0)
        )
        # Degree two is a non-differentiable norm boundary despite nonzero
        # opposite calibration response to its underlying coefficients.
        boundary = 2 - first
        assert p["power"][boundary] == 0
        np.testing.assert_array_equal(p["power_response"][boundary], 0)
        assert p["amplitude_undefined"][boundary]
        assert np.isnan(p["amplitude_response"][boundary]).all()
        assert np.isnan(p["amplitude_covariance"][boundary]).all()
        assert np.isnan(p["amplitude_covariance"][:, boundary]).all()
        assert direct([0, eps, 0])[boundary] == direct([0, -eps, 0])[boundary] > 0
        assert bool(p["cumulative_amplitude_undefined"][boundary]) == (first == 2)
        assert not p["cumulative_amplitude_undefined"][-1]
        return p

    for first in (0, 1, 2):
        old = compute(4 * GM, 2 * u.m, first)
        new = compute(2 * GM, 1 * u.m, first)
        factors = 2.0 ** (np.arange(first, 4) + 1)
        pscale = factors**2
        # Coefficient-space spectra are reference-dependent; squared power
        # factors apply to the Jacobian, their outer product to covariance.
        np.testing.assert_allclose(new["power"], old["power"] * pscale, rtol=2e-15)
        np.testing.assert_array_equal(
            new["power_response"], old["power_response"] * pscale[:, None]
        )
        np.testing.assert_allclose(
            new["power_covariance"],
            old["power_covariance"] * np.outer(pscale, pscale),
            rtol=5e-14,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            new["cumulative_power"],
            np.cumsum(old["power"] * pscale),
            rtol=2e-15,
        )
        # Opposite calibration yields negative cross-degree covariance
        # between degree 1 and 3 in both expansion references.
        if first <= 1:
            assert old["power_covariance"][1 - first, 3 - first] < 0
            assert new["power_covariance"][1 - first, 3 - first] < 0

    # An unreconciled reference or a mode extending outside the selected
    # band must not silently contribute.
    with pytest.raises(ValueError, match="aligned"):
        SpectralUncertainty(
            left,
            right.with_reference(gm=2 * GM, radius=1 * u.m),
            am,
            bm,
            mode_ids=IDS,
            complete=True,
            formal=COV,
        )
    with pytest.raises(ValueError, match="outside"):
        SpectralUncertainty(
            left.select(min_degree=1),
            right.select(min_degree=1),
            am,
            bm,
            mode_ids=IDS,
            complete=True,
            formal=COV,
        )
