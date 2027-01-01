import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, paired_sites
from thegeodesy.referencing import Epoch

from pygeoid.models._radial_terms import _surface_radial_terms


def test_surfaces():
    ids = ("a", "b", "c")
    epoch = Epoch(2451545, scale="tt")

    def sites(h, f=0):
        p = paired_sites(
            ids,
            [0, 45, 90] * u.deg,
            [0, 0, 0] * u.deg,
            h * u.m,
            ellipsoid=Ellipsoid("S", "Earth", 10 * u.m, f),
            frame="F",
            epoch=epoch,
        )
        return FieldSites(dict(zip(ids, p)))

    n = np.array([0, 1, 2])
    coeff = np.array([2.0, -3.0, 4.0])
    for heights, target in (
        (np.full(3, 2.0), 2 * u.m),
        (np.array([0.0, 2.0, 5.0]), [0, 2, 5] * u.m),
    ):
        r = 10 + heights
        v = coeff * (10 / r[:, None]) ** (n + 1)
        kw = dict(
            sample_ids=ids,
            sample_radius=r * u.m,
            sites=sites(heights),
            surface_ids=ids,
            surface_height=target,
            missing=[False, False, True],
        )
        got = _surface_radial_terms(n, v * u.m**2 / u.s**2, **kw)
        assert got.ids == ids
        np.testing.assert_allclose(got.radius.magnitude, r, rtol=2e-15)
        np.testing.assert_allclose(got.height.magnitude, heights, atol=2e-14)
        np.testing.assert_allclose(
            got.disturbance.magnitude[:2], (v @ (n + 1) / r)[:2], rtol=2e-14
        )
        np.testing.assert_allclose(
            got.anomaly.magnitude[:2], (v @ (n - 1) / r)[:2], rtol=2e-14
        )
        assert got.missing.tolist() == [False, False, True]
        assert np.isnan(got.disturbance.magnitude[2])
        with pytest.raises(ValueError):
            _surface_radial_terms(
                n, v * u.m**2 / u.s**2, **(kw | {"sample_ids": ids[::-1]})
            )
        with pytest.raises(ValueError):
            _surface_radial_terms(
                n, v * u.m**2 / u.s**2, **(kw | {"surface_height": -1 * u.m})
            )
    # Flattened geometry: a+height is not geocentric radius away from equator.
    with pytest.raises(ValueError):
        _surface_radial_terms(
            n, v * u.m**2 / u.s**2, **(kw | {"sites": sites(heights, 0.1)})
        )


def test_cancelling_degrees():
    p = paired_sites(
        ["a"],
        [0] * u.deg,
        [0] * u.deg,
        [0] * u.m,
        ellipsoid=Ellipsoid("S", "Earth", 1 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    # The degree-two term survives opposing degree-zero and degree-three
    # anomaly contributions, and degree one contributes exactly zero.
    kw = dict(
        sample_ids=("a",),
        sample_radius=[1] * u.m,
        sites=FieldSites({"a": p[0]}),
        surface_ids=("a",),
        surface_height=0 * u.m,
        missing=[False],
    )
    values = [[1e16, 1e20, 1, 5e15]] * u.m**2 / u.s**2
    got = _surface_radial_terms([0, 1, 2, 3], values, **kw)
    assert got.anomaly[0] == 1 * u.m / u.s**2
    with pytest.raises(ValueError):
        _surface_radial_terms([0, 1, 2, 3] * u.m, values, **kw)
