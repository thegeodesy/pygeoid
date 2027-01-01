import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models._density_field import _density_grid


@pytest.fixture
def fixture_grid():
    # Degree-two sectoral C/S both nonzero. Independent angular polynomial:
    # rho = 2500 + sqrt(15)/2*(1-mu²)*(40*cos(2lon)-25*sin(2lon)).
    h = Harmonics([2.5, 0, 0, 0, 0, 0.04], [0, 0, 0, 0, 0, -0.025])
    mu, weights = np.polynomial.legendre.leggauss(4)
    latitude = np.arcsin(mu) * u.rad
    longitude = np.arange(0, 360, 45) * u.deg
    kw = dict(
        density_unit=u.g / u.cm**3,
        radius=2 * u.km,
        body="Sphere",
        frame="F",
        longitude_bounds=(0, 360),
        mask=np.zeros((4, 8), bool),
        block_size=7,
        complete=True,
    )
    return h, latitude, longitude, mu, weights, kw


def test_gaussian_quadrature_and_order(fixture_grid):
    h, y, x, mu, w, kw = fixture_grid
    blocks = list(_density_grid(h, y, x, **kw))
    assert [len(b.ids) for b in blocks] == [7, 7, 7, 7, 4]
    assert tuple(key for b in blocks for key in b.ids) == tuple(map(str, range(32)))
    lat = np.concatenate([b.latitude.m_as(u.rad) for b in blocks])
    lon = np.concatenate([b.longitude.m_as(u.rad) for b in blocks])
    np.testing.assert_allclose(lat, np.repeat(y.m_as(u.rad), 8), atol=3e-16, rtol=0)
    np.testing.assert_allclose(lon, np.tile(x.m_as(u.rad), 4), atol=3e-16, rtol=0)
    rho = np.concatenate([b.values.m_as(u.kg / u.m**3) for b in blocks]).reshape(4, 8)
    angle = x.m_as(u.rad)
    expected = 2500 + np.sqrt(15) / 2 * (1 - mu[:, None] ** 2) * (
        40 * np.cos(2 * angle) - 25 * np.sin(2 * angle)
    )
    np.testing.assert_allclose(rho, expected, rtol=0, atol=3e-12)
    # Independent solid-angle integral: dOmega=dmu dlongitude.
    mean = np.sum(w[:, None] * rho) / (2 * len(angle))
    assert mean == pytest.approx(2500, abs=3e-12, rel=0)
    for b in blocks:
        assert b.mean.m_as(u.kg / u.m**3) == pytest.approx(2500, abs=3e-12, rel=0)
        assert b.radius.m_as(u.m) == 2000
        assert (b.body, b.frame, b.longitude_bounds) == ("Sphere", "F", (0, 360))


def test_mask_and_incomplete_support(fixture_grid):
    h, y, x, _, _, kw = fixture_grid
    mask = kw["mask"].copy()
    mask[1, 2] = True
    blocks = list(_density_grid(h, y, x, **(kw | {"mask": mask})))
    assert np.concatenate([b.mask for b in blocks]).tolist() == mask.ravel().tolist()
    values = np.concatenate([b.values.magnitude for b in blocks])
    assert np.isnan(values).sum() == 1 and np.isnan(values[10])
    assert blocks[0].mean.magnitude == pytest.approx(
        2500, abs=3e-12, rel=0
    )  # analytic C00, not masked sample mean
    with pytest.raises(ValueError, match="complete harmonic"):
        list(_density_grid(h, y, x, **(kw | {"complete": False})))
    with pytest.raises(ValueError, match="grid mask"):
        list(_density_grid(h, y, x, **(kw | {"mask": mask[:2]})))
    with pytest.raises(ValueError, match="seam"):
        list(
            _density_grid(
                h, y, [0, 180, 360] * u.deg, **(kw | {"mask": np.zeros((4, 3), bool)})
            )
        )
    with pytest.raises(ValueError, match="outside"):
        list(_density_grid(h, y, x, **(kw | {"longitude_bounds": (-180, 180)})))
    with pytest.raises(ValueError, match="duplicates"):
        list(
            _density_grid(
                h, y, [0, 0, 90] * u.deg, **(kw | {"mask": np.zeros((4, 3), bool)})
            )
        )
