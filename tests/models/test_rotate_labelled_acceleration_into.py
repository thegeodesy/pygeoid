import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._local_acceleration import _total_gravity
from pygeoid.models._site_field import _site_field


def test_total_gravity():
    m = GravityModel(
        name="X",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    p = paired_sites(
        ["a", "b"],
        [45, 90] * u.deg,
        [0, 0] * u.deg,
        [0, 0] * u.m,
        ellipsoid=Ellipsoid("E", "Earth", 2 * u.m, 0.2),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    sites = FieldSites(dict(zip(("a", "b"), p)))
    sample, missing = _site_field(m, sites, tide_system="zero-tide", mask=[False, True])
    original = sample.field.samples.rows.values.nominal.magnitude.copy()
    kw = dict(body="Earth", pole_longitudes={"b": 0 * u.deg})
    w = np.array([0.1, 0.2, 0.3])
    rows = _total_gravity(sample, missing, sites, omega=w * u.rad / u.s, **kw)
    reverse = _total_gravity(sample, missing, sites, omega=-w * u.rad / u.s, **kw)
    zero = _total_gravity(sample, missing, sites, omega=np.zeros(3) * u.rad / u.s, **kw)
    # Independent ellipsoid formula at geodetic 45 degrees and north pole.
    s = 2**-0.5
    N = 2 / np.sqrt(1 - 0.36 / 2)
    for i, (x, z, sinphi, cosphi) in enumerate(
        ((N * s, N * 0.64 * s, s, s), (0, 1.6, 1, 0))
    ):
        r = np.array([x, 0, z])
        basis = np.array([[-sinphi, 0, cosphi], [0, 1, 0], [-cosphi, 0, -sinphi]])
        g = -4 * r / np.linalg.norm(r) ** 3
        # Analytic centrifugal projection matrix from gradient of quadratic potential.
        mat = np.dot(w, w) * np.eye(3) - np.outer(w, w)
        c = mat @ r
        total = basis @ (g + c)
        expected_W = 4 / np.linalg.norm(r) + r @ c / 2
        for row in (rows[i], reverse[i]):
            np.testing.assert_allclose(
                row.total.magnitude, total, atol=2e-14, rtol=2e-14
            )
            np.testing.assert_allclose(
                row.potential.m_as(u.m**2 / u.s**2), expected_W, rtol=2e-14
            )
            np.testing.assert_allclose(
                row.direction, total / np.linalg.norm(total), atol=2e-14
            )
            np.testing.assert_allclose(
                row.magnitude.m_as(u.m / u.s**2), np.linalg.norm(total), rtol=2e-14
            )
        np.testing.assert_allclose(zero[i].total.magnitude, basis @ g, atol=2e-14)
        np.testing.assert_array_equal(zero[i].centrifugal.magnitude, [0, 0, 0])
        assert rows[i].missing == bool(i)
    assert abs(zero[0].total.magnitude[0]) > 0.1  # geodetic normal differs from radial
    assert abs(rows[1].total.magnitude[1]) > 0.01  # spin not parallel to pole
    np.testing.assert_array_equal(
        sample.field.samples.rows.values.nominal.magnitude, original
    )
    with pytest.raises(ValueError):
        _total_gravity(sample, missing, sites, omega=0 * u.rad / u.s, **kw)
    swapped = FieldSites(dict(reversed(tuple(sites.points.items()))))
    with pytest.raises(ValueError, match="sites"):
        _total_gravity(sample, missing, swapped, omega=w * u.rad / u.s, **kw)
    with pytest.raises(ValueError, match="mask"):
        _total_gravity(sample, ~missing, sites, omega=w * u.rad / u.s, **kw)
    with pytest.raises(ValueError, match="rotation"):
        _total_gravity(sample, missing, sites, omega=w / u.s, **kw)
