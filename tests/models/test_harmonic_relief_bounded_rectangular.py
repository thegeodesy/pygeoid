from importlib import import_module

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics, harmonic_size

from pygeoid.models._harmonic_heights import _rectangular_harmonic_heights


def test_polynomial_and_bounded_ellipsoidal_relief(monkeypatch):
    # Degree 1 fully normalised angular polynomial in geocentric latitude:
    # 3 + sqrt(3) [4 sin(psi) + 2 cos(psi) cos(lam) - cos(psi) sin(lam)].
    coeff = Harmonics([3, 4, 2], [0, 0, -1])
    e = Ellipsoid("oblate", "Earth", 3 * u.m, 0.2)
    lat = np.array([90, 45, -30, -90.0])
    lon = np.array([0, 90, 180, 360.0])
    mask = np.zeros((4, 4), bool)
    mask[1, 2] = True
    phi = np.deg2rad(lat)
    psi = np.arctan2((1 - 0.2) ** 2 * np.sin(phi), np.cos(phi))
    lam = np.deg2rad(lon)
    expected = 0.01 * (
        3
        + np.sqrt(3)
        * (
            4 * np.sin(psi[:, None])
            + np.cos(psi[:, None]) * (2 * np.cos(lam) - np.sin(lam))
        )
    )
    expected[mask] = np.nan
    module = import_module("pygeoid.models._harmonic_heights")
    original = module.geodetic_to_geocentric
    counts = []

    def check_geometry(phi, lam, h, **kwargs):
        counts.append(phi.size)
        assert h == 0 * u.m
        return original(phi, lam, h, **kwargs)

    monkeypatch.setattr(module, "geodetic_to_geocentric", check_geometry)
    for size in (1, 3, 4, 16):
        counts.clear()
        blocks = list(
            _rectangular_harmonic_heights(
                coeff,
                lat * u.deg,
                lon * u.deg,
                unit=u.cm,
                ellipsoid=e,
                missing=mask,
                block_size=size,
            )
        )
        assert max(counts) <= size
        assert [x for b in blocks for x in b.ids] == list(map(str, range(16)))
        for b in blocks:
            assert b.ellipsoid is e and b.height.units == u.m
            np.testing.assert_array_equal(b.missing, mask[b.row, b.column])
            np.testing.assert_allclose(
                b.geodetic_latitude.m_as(u.rad), phi[b.row], rtol=0, atol=1e-15
            )
            np.testing.assert_allclose(
                b.geocentric_latitude.m_as(u.rad), psi[b.row], rtol=0, atol=1e-15
            )
            np.testing.assert_allclose(
                b.longitude.m_as(u.rad), lam[b.column], rtol=0, atol=1e-15
            )
            np.testing.assert_allclose(
                b.height.m_as(u.m), expected[b.row, b.column], rtol=0, atol=2e-16
            )


def test_invalid_and_degree_limit():
    kw = dict(
        unit=u.m,
        ellipsoid=Ellipsoid("sphere", "Earth", 3 * u.m, 0),
        missing=[[False]],
        block_size=1,
    )
    coeff = Harmonics([1], [0])
    for args, options in [
        (([91] * u.deg, [0] * u.deg), kw),
        (([0] * u.deg, [0] * u.deg), kw | {"unit": u.s}),
        (([0] * u.deg, [0] * u.deg), kw | {"missing": [[1]]}),
        (([0] * u.deg, [0] * u.deg), kw | {"block_size": 0}),
    ]:
        with pytest.raises(ValueError):
            list(_rectangular_harmonic_heights(coeff, *args, **options))
    zeros = np.zeros(harmonic_size(2191))
    high = Harmonics(zeros, zeros)
    with pytest.raises(ValueError, match="2190"):
        next(_rectangular_harmonic_heights(high, [0] * u.deg, [0] * u.deg, **kw))
