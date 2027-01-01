from dataclasses import FrozenInstanceError, replace
from math import asin, sqrt

import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, GeodesicPath
from thegeodesy.gravity import LevelEllipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel, GravityReference, gravity_profile
from pygeoid.models._model_pair import _ComparisonSpecification
from pygeoid.models._reference_settings import _reference_settings

EPOCH = Epoch(2451545, scale="tt")
META = dict(radius=6371 * u.km, epoch=EPOCH, tide_system="zero-tide", datum="D")


@pytest.mark.parametrize(
    "name,gm,f",
    [
        ("GRS80", 3986005e8, 1 / 298.257222101),
        ("WGS84", 3986004.418e8, 1 / 298.257223563),
    ],
)
def test_named(name, gm, f):
    r = GravityReference.named(name, **META)
    assert r.gm.m_as(u.m**3 / u.s**2) == gm
    assert r.ellipsoid.semi_major_axis == 6378137 * u.m
    assert r.omega == 7.292115e-5 * u.rad / u.s
    assert r.radius == META["radius"]
    # Moritz published f rounded in the last quoted digit.
    assert r.ellipsoid.flattening == pytest.approx(f, rel=2e-11)
    # Equipotential formula with independent scalar arithmetic and constants.
    e = sqrt(f * (2 - f))
    expected = gm / 6378137 * asin(e) / e + (7.292115e-5 * 6378137) ** 2 / 3
    assert r.u0.m_as(u.m**2 / u.s**2) == pytest.approx(expected, abs=1e-6, rel=0)
    assert name == r.ellipsoid.name
    assert r.epoch == EPOCH
    assert r.tide_system == "zero-tide"
    with pytest.raises(FrozenInstanceError):
        r.datum = "other"
    copy = r.radius
    copy.ito(u.km)
    assert r.radius.units == u.m


def test_custom_reference_and_profile():
    surface = Ellipsoid("sphere", "Earth", 3 * u.m, 0)
    field = LevelEllipsoid(surface, 6 * u.m**3 / u.s**2, 0 * u.rad / u.s)
    args = dict(META, radius=2 * u.m, u0=2 * u.m**2 / u.s**2, provenance="synthetic")
    ref = GravityReference(field, **args)
    assert ref.u0 == field.gm / surface.semi_major_axis
    model = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    spec = _ComparisonSpecification(
        model.gm,
        model.radius,
        "Earth",
        "F",
        "zero-tide",
        "4pi",
        0,
        0,
        surface,
        (True, True),
    )
    profile = gravity_profile(
        model,
        GeodesicPath([0, 0] * u.deg, [0, 90] * u.deg, ellipsoid=surface),
        [0] * u.m,
        height=0 * u.m,
        frame="F",
        epoch=EPOCH,
    )
    result = _reference_settings(profile, spec, reference=ref, expected_datum="D")
    assert result.u0 == ref.u0 and result.comparison.gm != ref.gm
    for bad in (
        dict(radius=3 * u.m),
        dict(epoch=Epoch(2451546, scale="tt")),
        dict(tide_system="mean-tide"),
        dict(datum="other"),
    ):
        with pytest.raises(ValueError):
            _reference_settings(
                profile,
                spec,
                reference=GravityReference(field, **(args | bad)),
                expected_datum="D",
            )
    for bad in (dict(radius=2 * u.s), dict(u0=2 * u.m)):
        with pytest.raises(ValueError):
            GravityReference(field, **(args | bad))
    with pytest.raises(ValueError):
        _reference_settings(
            replace(profile, omega=1 * u.rad / u.s),
            spec,
            reference=ref,
            expected_datum="D",
        )
    with pytest.raises(ValueError):
        GravityReference.named("ICGEM default", **META)
