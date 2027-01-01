import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source

from pygeoid.estimation._anomaly_modes import _anomaly_modes

G = u.m / u.s**2
IDS = ("p", "q")


def vector(values, unit, responses, *, ids=IDS, mask=None):
    return ObservationVector(
        ids, Quantity.from_responses(np.array(values) * unit, responses), mask
    )


def options():
    return dict(
        normal_gradient=(IDS, [-0.002, -0.003] / u.s**2),
        normal_gravity=(IDS, [9.8, 10.0] * G),
        radius=(IDS, [6371000, 6400000] * u.m),
    )


def test_signed_full_and_spherical_against_analytic_height_perturbations():
    common = Source("common", True)
    separate = Source("separate", True)
    z = np.array([3.0, -2.0])
    df = np.array([0.02, -0.03])
    ds = np.array([0.04, 0.05])
    other = np.array([0.005, -0.002])
    q_height = np.array([20.0, -10.0])
    kw = options()
    # Independently prescribed local normal field gamma(h) = gamma(Q) +
    # k(h-hQ) + c(h-hQ)^2; Q shifts by minus delta-zeta.
    k = np.array([-0.002, -0.003])
    gamma = np.array([9.8, 10.0])
    r = np.array([6371000, 6400000])
    zeta = np.array([15.0, 30.0])
    g = vector([10.0, 9.9], G, {common: df[:, None], separate: other[:, None]})
    radial = vector([0.01, 0.02], G, {common: ds[:, None]})
    height = vector(zeta, u.m, {common: z[:, None]})
    result = _anomaly_modes(g, radial, height, **kw)

    def full(e):
        h = q_height - e * z
        return (
            np.array([10.0, 9.9])
            + e * df
            - (gamma + k * (h - q_height) + 1e-5 * (h - q_height) ** 2)
        )

    def spherical(e):
        T = gamma * (zeta + e * z)
        return np.array([0.01, 0.02]) + e * ds - 2 * T / r

    eps = 1e-4
    # Full differences subtract values around 10 m/s²; 1e-10 m/s²
    # allows roundoff divided by eps, far below either response scale.
    for output, model in ((result.full, full), (result.spherical, spherical)):
        x = output.values
        np.testing.assert_array_equal(x.nominal.m_as(G), [0, 0])
        np.testing.assert_allclose(
            x.responses[common].toarray().ravel(),
            (model(eps) - model(-eps)) / (2 * eps),
            rtol=0,
            atol=1e-10,
        )
    f = df + k * z
    s = ds - 2 * gamma / r * z
    np.testing.assert_allclose(
        result.full.values.covariance(result.spherical.values).m_as(G**2),
        np.outer(f, s),
        rtol=0,
        atol=1e-16,
    )
    np.testing.assert_array_equal(
        result.full.values.responses[separate].toarray().ravel(), other
    )


def test_shared_unknown_cancellation_and_native_units():
    shared = Source("height", False)
    unrelated = Source("height", False)  # same label is not the same source
    # Exact binary height factors, both -0.5 / s². A 2 m height mode
    # cancels the +1 m/s² gravity mode. Use mGal and centimetres as
    # input units to exercise combination before conversion.
    g = vector([0, 0], u.mGal, {shared: [[100000.0], [-100000.0]]})
    z = vector([0, 0], u.cm, {shared: [[200.0], [-200.0]]})
    kw = dict(
        normal_gradient=(IDS, [-0.5, -0.5] / u.s**2),
        normal_gravity=(IDS, [8, 8] * G),
        radius=(IDS, [32, 32] * u.m),
    )
    result = _anomaly_modes(g, g, z, **kw)
    for out in (result.full, result.spherical):
        assert out.values.uncertainty.missing == ()
        np.testing.assert_array_equal(out.values.covariance(out.values).m_as(G**2), 0)
    # A display-unit conversion must not relabel a response matrix from
    # one unit as though it were in its original unit.
    displayed_g = ObservationVector(IDS, g.values.to(u.Gal))
    displayed_z = ObservationVector(IDS, z.values.to(u.km))
    converted = _anomaly_modes(displayed_g, displayed_g, displayed_z, **kw)
    for out in (converted.full, converted.spherical):
        assert out.values.uncertainty.missing == ()
        np.testing.assert_array_equal(out.values.covariance(out.values).m_as(G**2), 0)
    different = vector([0, 0], u.cm, {unrelated: [[200], [-200]]})
    out = _anomaly_modes(g, g, different, **kw).full.values
    assert len(out.uncertainty.missing) == 2


def test_missing_height_masks_order_and_dimensions():
    g = vector([0, 0], G, {}, mask=[True, False])
    s = vector([0, 0], G, {})
    z = vector([0, 0], u.m, {}, mask=[False, True])
    kw = options()
    missing = _anomaly_modes(g, s, None, **kw)
    assert missing.ids == IDS and missing.full is missing.spherical is None
    result = _anomaly_modes(g, s, z, **kw)
    assert result.full.mask == (True, True)
    assert result.spherical.mask == (False, True)
    with pytest.raises(ValueError, match="matched"):
        _anomaly_modes(g, s, z.take(IDS[::-1]), **kw)
    for bad in (
        dict(normal_gradient=(IDS[::-1], [-1, -1] / u.s**2)),
        dict(normal_gravity=(IDS, [0, 1] * G)),
        dict(radius=(IDS, [1, 0] * u.m)),
        dict(radius=(IDS, [1] * u.m)),
        dict(radius=(IDS, u.Quantity(np.ma.array([1, 1], mask=[True, False]), u.m))),
    ):
        with pytest.raises(ValueError):
            _anomaly_modes(g, s, z, **(kw | bad))
    with pytest.raises((ValueError, TypeError)):
        _anomaly_modes(g, s, vector([0, 0], G, {}), **kw)
    with pytest.raises((ValueError, TypeError)):
        _anomaly_modes(g, s, z, **(kw | dict(normal_gradient=(IDS, [1, 2] * G))))
