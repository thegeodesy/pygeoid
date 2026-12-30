"""Directed comparisons using a point mass and independent GRS80 controls."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy.data import DatasetFile, ObservationVector
from thegeodesy.data.records import load_record, save_record
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import GRS80, LevelEllipsoid, normal_gravity
from thegeodesy.metrology import Quantity
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid import u
from pygeoid.models import GravitySurvey
from pygeoid.reductions import NormalGravityReduction

SPHERE = LevelEllipsoid(
    Ellipsoid("test", "body", 1000 * u.km, 0), 1e13 * u.m**3 / u.s**2, 0 * u.rad / u.s
)
ATOL = 2e-9  # mGal. Allow conversion and subtraction at the 10^6 mGal scale.


def pair():
    shift = Quantity(0 * u.m, uncertainty=2, name="shared height zero")
    height = Height(
        Quantity.exact([0, 1e6] * u.m) + shift,
        VerticalReference("ellipsoidal", "test", None),
    )
    measured = Quantity([1000003, 249995] * u.mGal, uncertainty=[0.5, 1])
    g = measured - shift * (1.5 * u.mGal / u.m)
    return GravitySurvey(
        ObservationVector(("B", "A"), g.to(u.uGal), (False, True)),
        Quantity([30, 50] * u.deg, name="latitude"),
        Quantity([11, 5] * u.deg, name="longitude"),
        height,
        "Synthetic point mass",
        DatasetFile("pair", "1", "test.dat", 100, "a" * 64),
    )


def test_signed_contribution_and_common_height_error(tmp_path):
    readings = pair()
    reduction = NormalGravityReduction(
        readings, comparison="disturbance", law="closed", field=SPHERE
    )
    term, result = reduction.signed_term, reduction.result

    # GM / (a + h)^2 is 10 and 2.5 m/s², independent of latitude.
    assert term.ids == result.ids == ("B", "A")
    assert term.mask == result.mask == (False, True)
    assert result.active.ids == ("B",)
    assert_allclose(
        term.values.nominal.m_as(u.mGal), [-1e6, -250000], atol=ATOL, rtol=0
    )
    assert_allclose(result.values.nominal.m_as(u.mGal), [3, -5], atol=ATOL, rtol=0)
    assert not result.values.uncertainty.missing

    # d(-gamma)/dh = (2, 0.25) mGal/m. For the common 2 m uncertainty
    # the residual responses are 2 * ((2, 0.25) - 1.5) = (1, -2.5) mGal.
    q = result.values
    expected = [[1.25, -2.5], [-2.5, 7.25]]
    assert_allclose(q.covariance(q).m_as(u.mGal**2), expected, rtol=2e-14)

    path = tmp_path / "signed.json"
    save_record(path, reduction.record())
    data = load_record(path)
    assert data["schema"] == "normal-gravity-reduction/1"
    assert data["source"] == readings.source
    assert data["processing"] == readings.processing
    assert data["height"].reference == readings.height.reference
    assert data["law"] == "closed"
    assert data["comparison"] == "disturbance"
    assert data["field"] == dict(
        surface=SPHERE.surface, gm_m3_s2=1e13, omega_rad_s=0, j2=0
    )
    restored = data["result"].values
    recomputed = data["observed"].values.to(u.mGal) + data["signed_term"].values
    assert_allclose(
        restored.covariance(recomputed).m_as(u.mGal**2), expected, rtol=2e-14
    )
    assert_allclose((restored - recomputed).nominal.m_as(u.mGal), 0, atol=ATOL, rtol=0)
    assert data["result"].mask == result.mask


def point(kind):
    return GravitySurvey(
        ObservationVector(("one",), Quantity([9.78150] * u.m / u.s**2, name="sensor")),
        Quantity([np.deg2rad(38)] * u.rad, name="latitude"),
        Quantity([-105] * u.deg, name="longitude"),
        Height(
            Quantity([6] * u.km, name="altitude"), VerticalReference(kind, "test", None)
        ),
        "Synthetic measured gravity",
    )


@pytest.mark.parametrize(
    ("law", "normal"),
    [
        ("closed", 9.781438915074778),
        ("latitude", 9.781439211276714),
        ("equator", 9.781439429554514),
        ("linear", 9.781413609551679),
    ],
)
def test_distinct_grs80_laws_and_proxy(law, normal):
    # Independently evaluated field at 38 degrees and 6 km.
    for kind, comparison in (
        ("ellipsoidal", "disturbance"),
        ("orthometric", "orthometric-proxy"),
    ):
        survey = point(kind)
        r = NormalGravityReduction(survey, comparison=comparison, law=law)
        assert r.field is GRS80
        assert r.survey.height.reference.kind == kind
        assert r.record()["comparison"] == comparison
        q = r.result.values
        assert_allclose(
            q.nominal.m_as(u.mGal), [(9.78150 - normal) * 1e5], atol=ATOL, rtol=0
        )
        assert set(q.uncertainty.missing) == {"sensor", "latitude", "altitude"}


@pytest.mark.parametrize(
    ("kind", "comparison"),
    [
        ("orthometric", "disturbance"),
        ("ellipsoidal", "orthometric-proxy"),
        ("normal", "orthometric-proxy"),
        ("local", "disturbance"),
        ("ellipsoidal", "anomaly"),
        ("orthometric", None),
    ],
)
def test_wrong_or_implicit_height(kind, comparison):
    with pytest.raises(ValueError, match="height kind"):
        NormalGravityReduction(point(kind), comparison=comparison, law="closed")


def test_reject_missing_policy_and_double_subtraction():
    data = point("ellipsoidal")
    with pytest.raises(TypeError):
        NormalGravityReduction(data, law="closed")
    with pytest.raises(TypeError):
        NormalGravityReduction(data, comparison="disturbance")
    r = NormalGravityReduction(data, comparison="disturbance", law="closed")
    for bad in (r, r.result, r.signed_term, r.record()):
        with pytest.raises(TypeError, match="unreduced"):
            NormalGravityReduction(bad, comparison="disturbance", law="closed")
    with pytest.raises(TypeError, match="level ellipsoid"):
        replace(r, field=GRS80.surface)
    with pytest.raises(ValueError):
        replace(r, law="unspecified")


@pytest.mark.parametrize("unit", [u.Gal, u.uGal, u.mGal, u.m / u.s**2])
@pytest.mark.parametrize("law", ["closed", "latitude", "equator"])
def test_shared_unknowns_cancel_before_and_after_unit_changes(unit, law):
    readings = pair()
    h = Height(
        Quantity([1500, -17] * u.m, name="height"),
        VerticalReference("ellipsoidal", "GRS80", None),
    )
    lat = Quantity([35, 45] * u.deg, name="latitude")
    gamma = normal_gravity(lat, ellipsoidal_height=h.values, law=law)
    model = gamma.to(unit) + (10 * u.mGal).to(unit)
    for values in (model, model.to(u.Gal), model.to(u.uGal)):
        survey = replace(
            readings,
            latitude=lat,
            height=h,
            gravity=ObservationVector(("B", "A"), values),
        )
        q = NormalGravityReduction(
            survey, comparison="disturbance", law=law
        ).result.values
        assert_allclose(q.nominal.m_as(u.mGal), 10, rtol=0, atol=ATOL)
        assert not q.uncertainty.missing


@pytest.mark.parametrize("value", [[6] * u.km, [6000] * u.m])
@pytest.mark.parametrize(
    ("gradient", "missing"), [(0.3086, ()), (0.3086 + 1e-14, ("altitude",))]
)
def test_linear_height_response_cancels_only_for_matching_gradient(
    tmp_path, value, gradient, missing
):
    survey = point("ellipsoidal")
    h = Quantity(value, name="altitude")
    model = Quantity.exact([980500] * u.mGal) - h * (gradient * u.mGal / u.m)
    survey = replace(
        survey,
        latitude=Quantity.exact([45] * u.deg),
        height=Height(h, survey.height.reference),
        gravity=ObservationVector(("one",), model),
    )

    # Saving the reading in Gal must preserve its mGal response and the
    # link to the same height source in an independently saved file.
    save_record(tmp_path / "height", survey.height)
    save_record(tmp_path / "gravity", ObservationVector(("one",), model.to(u.Gal)))
    restored = replace(
        survey,
        height=load_record(tmp_path / "height"),
        gravity=load_record(tmp_path / "gravity"),
    )

    for readings in (survey, restored):
        r = NormalGravityReduction(readings, comparison="disturbance", law="linear")
        assert r.signed_term.values.uncertainty.missing == ("altitude",)
        assert r.result.values.uncertainty.missing == missing

    # A different source with the same name and nominal height cannot cancel.
    independent = Height(Quantity(value, name="altitude"), survey.height.reference)
    r = NormalGravityReduction(
        replace(restored, height=independent), comparison="disturbance", law="linear"
    )
    assert r.result.values.uncertainty.missing == ("altitude", "altitude")


def test_reject_unphysical_linear_extrapolation():
    data = point("ellipsoidal")
    height = Height([4000] * u.km, data.height.reference)
    with pytest.raises(ValueError, match="nonpositive"):
        NormalGravityReduction(
            replace(data, height=height), comparison="disturbance", law="linear"
        )
