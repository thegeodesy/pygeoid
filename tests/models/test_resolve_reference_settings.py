from dataclasses import replace

import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, GeodesicPath
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel, gravity_profile
from pygeoid.models._model_pair import _ComparisonSpecification
from pygeoid.models._reference_settings import _reference_settings


def test_reference():
    e = Ellipsoid("sphere", "Earth", 3 * u.m, 0)
    m = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    p = gravity_profile(
        m,
        GeodesicPath([0, 0] * u.deg, [0, 90] * u.deg, ellipsoid=e),
        [0] * u.m,
        height=0 * u.m,
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    spec = _ComparisonSpecification(
        m.gm, m.radius, "Earth", "F", "zero-tide", "4pi", 0, 0, e, (True, True)
    )
    kw = dict(
        ellipsoid=e,
        omega=0 * u.rad / u.s,
        u0=2 * u.m**2 / u.s**2,
        datum="D",
        expected_datum="D",
        provenance="synthetic",
    )
    r = _reference_settings(p, spec, **kw)
    assert r.comparison.radius == 2 * u.m and r.ellipsoid == e
    with pytest.raises(ValueError):
        _reference_settings(p, replace(spec, radius=3 * u.m), **kw)
    for bad in [
        replace(spec, max_degree=1),
        replace(spec, normalisation="schmidt"),
        replace(spec, complete=(False, True)),
    ]:
        with pytest.raises(ValueError):
            _reference_settings(p, bad, **kw)
