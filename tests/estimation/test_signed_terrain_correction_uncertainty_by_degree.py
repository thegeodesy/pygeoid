import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.estimation._bouguer_modes import _bouguer_modes
from pygeoid.models._height_comparison import _HeightConvention

IDS = (
    "C:0:0",
    "C:1:0",
    "C:1:1",
    "S:1:1",
    "C:2:0",
    "C:2:1",
    "C:2:2",
    "S:2:1",
    "S:2:2",
)
ACC = u.m / u.s**2
DEN = u.kg / u.m**3
G = 1 / (4 * np.pi) * u.m**3 / u.kg / u.s**2
CONVENTION = _HeightConvention(
    Ellipsoid("test", "Earth", 2.0 * u.m, 0),
    VerticalReference("orthometric", "geoid", "zero-tide"),
    "body-fixed",
    "geocentric",
    "signed",
)


def options(**overrides):
    return (
        dict(
            convention=CONVENTION,
            density=2.0 * DEN,
            radius=2.0 * u.m,
            evaluation_radius=4.0 * u.m,
            gravitational_constant=G,
            functional="spherical-disturbance",
            restore=True,
        )
        | overrides
    )


def test_signed_degree_factors_and_correlated_sources():
    shared = Source("shared", True)
    separate = Source("relief", True)
    h = np.arange(-4, 5, dtype=float)
    dh = np.ones(9) * 0.2
    dh2 = np.arange(9) * 0.1
    relief = ObservationVector(
        IDS,
        Quantity.from_responses(
            h * u.m,
            {
                shared: dh[:, None],
                separate: dh2[:, None],
            },
        ),
        (False,) * 8 + (True,),
    )
    inputs = dict(
        density=Quantity.from_responses(2.0 * DEN, {shared: [[0.3]]}),
        radius=Quantity.from_responses(2.0 * u.m, {shared: [[0.4]]}),
        evaluation_radius=Quantity.from_responses(4.0 * u.m, {shared: [[0.1]]}),
    )
    degree = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])

    # Independent power law from the exterior solution -dV/dr, with
    # spherical anomaly subtracting 2V/r. Fixed analytic n=0,1,2 checks.
    def reference(e, t, anomaly):
        R, r, density = 2 + 0.4 * e, 4 + 0.1 * e, 2 + 0.3 * e
        potential = (
            density
            * (h + dh * e + dh2 * t)
            * R ** (degree + 2)
            / ((2 * degree + 1) * r ** (degree + 1))
        )
        return (degree + 1 - 2 * anomaly) * potential / r

    for anomaly, factors in (
        (False, [1 / 2, 1 / 6, 3 / 40]),
        (True, [-1 / 2, 0, 1 / 40]),
    ):
        kw = options(
            **inputs,
            functional=("spherical-anomaly" if anomaly else "spherical-disturbance"),
        )
        add = _bouguer_modes(relief, **kw)
        remove = _bouguer_modes(relief, **(kw | {"restore": False}))
        assert add.ids == IDS and add.mask == relief.mask
        np.testing.assert_allclose(
            add.values.nominal.m_as(ACC)[:8],
            (h * np.array(factors)[degree])[:8],
            rtol=2e-15,
        )
        eps = 1e-5
        jac = np.column_stack(
            [
                (reference(eps, 0, anomaly) - reference(-eps, 0, anomaly)) / (2 * eps),
                (reference(0, eps, anomaly) - reference(0, -eps, anomaly)) / (2 * eps),
            ]
        )
        for j, source in enumerate((shared, separate)):
            response = add.values.responses[source].toarray()[:, 0]
            np.testing.assert_allclose(response[:8], jac[:8, j], rtol=1e-7, atol=1e-10)
            np.testing.assert_array_equal(
                response, -remove.values.responses[source].toarray()[:, 0]
            )
            if anomaly:
                np.testing.assert_array_equal(response[1:4], 0)
        covariance = add.values.covariance(add.values).m_as(ACC**2)
        np.testing.assert_allclose(
            covariance[:8, :8], (jac @ jac.T)[:8, :8], rtol=1e-7, atol=1e-10
        )


def test_shared_unknown_exact_radius_cancellation_and_dimensionless_height():
    common = Source("radius", False)
    radius = Quantity.from_responses(2.0 * u.m, {common: [[0.5]]})
    relief = ObservationVector(IDS, Quantity.exact(np.ones(9) * u.m))
    kw = options(radius=radius, evaluation_radius=radius)
    result = _bouguer_modes(relief, **kw)
    assert result.values.uncertainty.missing == ()
    np.testing.assert_array_equal(
        result.values.covariance(result.values).m_as(ACC**2), 0
    )
    scaled = ObservationVector(IDS, Quantity.exact(np.ones(9) * 0.5 * u.dimensionless))
    out = _bouguer_modes(scaled, **kw)
    np.testing.assert_array_equal(
        out.values.nominal.m_as(ACC), result.values.nominal.m_as(ACC)
    )
    np.testing.assert_allclose(
        out.values.responses[common].toarray()[:, 0],
        out.values.nominal.m_as(ACC) * 0.25,
        rtol=1e-15,
    )


def test_invalid_and_zero_support():
    relief = ObservationVector(IDS, Quantity.exact(np.zeros(9) * u.m))
    zero = _bouguer_modes(relief, **options())
    np.testing.assert_array_equal(zero.values.nominal.m_as(ACC), 0)
    for bad in (
        dict(functional="classical-anomaly"),
        dict(functional="full-anomaly"),
        dict(functional="simple-bouguer"),
        dict(radius=0 * u.m),
        dict(evaluation_radius=1 * u.m),
        dict(density=np.nan * DEN),
        dict(convention=CONVENTION._replace(latitude_kind="geodetic")),
        dict(convention=CONVENTION._replace(surface="ocean-surface")),
    ):
        with pytest.raises(ValueError):
            _bouguer_modes(relief, **options(**bad))
    swapped = ObservationVector(IDS[::-1], relief.values)
    with pytest.raises(ValueError):
        _bouguer_modes(swapped, **options())
