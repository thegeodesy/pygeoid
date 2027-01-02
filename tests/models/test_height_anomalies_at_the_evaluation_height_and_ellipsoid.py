import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, ScalarSamples
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GlobalGravityModel, GravityReference

POT = u.m**2 / u.s**2
ACC = u.m / u.s**2
GM = u.m**3 / u.s**2


@pytest.fixture
def control():
    surface = Ellipsoid("sphere", "Earth", 2 * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    points = paired_sites(
        ["station"] * 3,
        [0] * 3 * u.deg,
        [0] * 3 * u.deg,
        [1, 2, 0] * u.m,
        ellipsoid=surface,
        frame="F",
        epoch=epoch,
    )
    sites = FieldSites(dict(zip(("a", "b", "zero"), points, strict=True)))
    field = LevelEllipsoid(surface, 4 * GM, 0 * u.rad / u.s)
    reference = GravityReference(
        field,
        radius=3 * u.m,
        u0=2 * POT,
        epoch=epoch,
        tide_system="zero-tide",
        datum="D",
        provenance="synthetic",
    )
    model = GlobalGravityModel(
        name="control",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=6 * GM,
        radius=2 * u.m,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0]),
    )
    return (
        model,
        sites,
        dict(
            reference=reference,
            include_zero_degree=True,
            include_datum=False,
            datum="D",
            w0=None,
            mask=[False, True, False],
            pole_longitudes={},
        ),
    )


def test_both_bruns_choices_with_monopole_and_datum(control):
    model, sites, options = control
    for at_zero, r in ((False, np.array([3, 4, 2])), (True, np.full(3, 2))):
        result = model.height_anomaly_sites(
            sites,
            at_zero=at_zero,
            **(options | {"include_datum": True, "w0": 2.5 * POT}),
        )
        assert result.requested_sites is sites and result.at_zero is at_zero
        assert result.total.ids == sites.ids
        assert result.total.mask == (False, True, False)
        np.testing.assert_allclose(
            result.effective_height.values.nominal.m_as(u.m), r - 2, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            result.normal_gravity.values.nominal.m_as(ACC), 4 / r**2, atol=1e-14, rtol=0
        )
        # W-U=(6-4)/r; gamma=4/r², independent of the expansion radius.
        np.testing.assert_allclose(
            result.disturbing.values.nominal.m_as(u.m), r / 2, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            result.datum.values.nominal.m_as(u.m), -(r**2) / 8, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            result.total.values.nominal.m_as(u.m), r / 2 - r**2 / 8, atol=1e-14, rtol=0
        )
        removed = model.height_anomaly_sites(
            sites, at_zero=at_zero, **(options | {"include_zero_degree": False})
        )
        np.testing.assert_array_equal(removed.total.values.nominal.m_as(u.m), 0)
    with pytest.raises(ValueError, match="degree-zero"):
        model.select(min_degree=1).height_anomaly_sites(sites, at_zero=True, **options)


def test_common_normal_uncertainty_and_mask_union(control):
    model, sites, options = control
    source = Source("common normal GM", True)
    r = np.array([3, 4, 2])
    ids = sites.ids[::-1]
    reversed_sites = FieldSites({k: sites.points[k] for k in ids})
    # Normal GM has a signed response of 0.25 m³/s² to one shared source.
    # It changes both U and gamma; do not treat them as independent.
    potential = Quantity.from_responses(
        (4 / r[::-1]) * POT, {source: (0.25 / r[::-1])[:, None]}
    )
    gamma = Quantity.from_responses(
        (4 / r[::-1] ** 2) * ACC, {source: (0.25 / r[::-1] ** 2)[:, None]}
    )
    u_samples = ScalarSamples(reversed_sites, ObservationVector(ids, potential))
    g_samples = ScalarSamples(
        reversed_sites, ObservationVector(ids, gamma, (True, False, False))
    )
    result = model.height_anomaly_sites(
        sites,
        at_zero=False,
        normal=u_samples,
        normal_gravity=g_samples,
        **options,
    )
    assert result.total.mask == (False, True, True)
    # d[(6-GM_ref)r/GM_ref]/dGM_ref = -6r/GM_ref².
    signed = -6 * r / 16 * 0.25
    np.testing.assert_allclose(
        result.total.values.responses[source].toarray()[:, 0],
        signed,
        atol=1e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.total.values.covariance(result.total.values).m_as(u.m**2),
        np.outer(signed, signed),
        atol=1e-14,
        rtol=0,
    )
    assert result.total.ids == sites.ids
    with pytest.raises(ValueError, match="support"):
        model.height_anomaly_sites(
            sites, at_zero=True, normal_gravity=g_samples, **options
        )
    with pytest.raises(ValueError, match="positive"):
        model.height_anomaly_sites(
            sites,
            at_zero=False,
            normal_gravity=ScalarSamples(
                sites, ObservationVector(sites.ids, Quantity.exact([1, 0, 1] * ACC))
            ),
            **options,
        )


def test_polar_surface_projection_and_declared_meridian(control):
    model, _, options = control
    ref = options["reference"]
    p = paired_sites(
        ["pole"],
        [90] * u.deg,
        [90] * u.deg,
        [2] * u.m,
        ellipsoid=ref.ellipsoid,
        frame="F",
        epoch=ref.epoch,
    )
    sites = FieldSites({"visit": p[0]})
    options |= {"mask": [False], "pole_longitudes": {"visit": 90 * u.deg}}
    result = model.height_anomaly_sites(sites, at_zero=True, **options)
    assert result.total.ids == ("visit",)
    np.testing.assert_allclose(
        result.total.values.nominal.m_as(u.m), [1], atol=1e-14, rtol=0
    )
    with pytest.raises(ValueError):
        model.height_anomaly_sites(
            sites, at_zero=True, **(options | {"pole_longitudes": {}})
        )
