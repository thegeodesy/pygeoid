from importlib import import_module

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._radial_blocks import _radial_blocks


def model(coefficients=Harmonics([1], [0])):
    return GravityModel(
        name="Control",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=4 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=coefficients,
    )


def params(ny, nx):
    return dict(
        ellipsoid=Ellipsoid("sphere", "Earth", 2 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
        mask=np.zeros((ny, nx), dtype=bool),
        slab_size=2,
        block_size=4,
    )


def gather(blocks):
    return tuple(
        np.concatenate(
            [
                q if k in (0, 3) else q.m_as((u.m / u.s**2, u.s**-2)[k - 1])
                for q in (b[k] for b in blocks)
            ]
        )
        for k in range(4)
    )


def test_partial_last_slab_and_empty_masks(monkeypatch):
    module = import_module("pygeoid.models._radial_blocks")
    ring = module._radial_ring_sampling
    paired = module._paired_radial
    ring_calls = []
    paired_calls = []

    def ring_checked(model, lat, lon, h, **kw):
        ring_calls.append(len(lat))
        assert len(lat) <= 2 and len(lon) <= kw["block_size"]
        return ring(model, lat, lon, h, **kw)

    def paired_checked(model, lat, lon, h, **kw):
        paired_calls.append(len(lat))
        assert len(lat) <= kw["block_size"]
        return paired(model, lat, lon, h, **kw)

    monkeypatch.setattr(module, "_radial_ring_sampling", ring_checked)
    monkeypatch.setattr(module, "_paired_radial", paired_checked)
    y = np.array([90, 65, 32, 1, -90])
    x = np.array([23, 203, 383])
    h = np.array([0, 0.25, 0.5, 1, 2])
    kw = params(5, 3)
    it = _radial_blocks(model(), y * u.deg, x * u.deg, h * u.m, **kw)
    assert not ring_calls
    first = next(it)
    assert ring_calls == [2]
    blocks = [first, *it]
    assert ring_calls == [2, 2, 1]
    assert not paired_calls
    assert [len(b.ids) for b in blocks] == [6, 6, 3]
    ids, d, dd, missing = gather(blocks)
    r = 2 + np.repeat(h, 3)
    np.testing.assert_array_equal(ids, np.arange(15))
    np.testing.assert_array_equal(missing, False)
    np.testing.assert_allclose(d, -4 / r**2, atol=2e-15, rtol=0)
    np.testing.assert_allclose(dd, 8 / r**3, atol=2e-15, rtol=0)
    # First slab entirely masked; partial mask in second triggers paired path;
    # last valid ring still follows ring path. All original IDs remain.
    kw["mask"][:2] = True
    kw["mask"][2, 1] = True
    ring_calls.clear()
    blocks = list(_radial_blocks(model(), y * u.deg, x * u.deg, h * u.m, **kw))
    assert ring_calls == [1] and paired_calls == [4, 1]
    ids, d, dd, missing = gather(blocks)
    np.testing.assert_array_equal(ids, np.arange(15))
    np.testing.assert_array_equal(missing, kw["mask"].ravel())
    assert np.isnan(d[missing]).all() and np.isnan(dd[missing]).all()
    np.testing.assert_allclose(d[~missing], (-4 / r**2)[~missing], atol=2e-15, rtol=0)
    np.testing.assert_allclose(dd[~missing], (8 / r**3)[~missing], atol=2e-15, rtol=0)


def test_tesseral_coarse_seam_ring_and_paired():
    c21, s21, c22, s22 = 0.07, -0.02, 0.04, -0.03
    m = model(Harmonics([1, 0, 0, 0, c21, c22], [0, 0, 0, 0, s21, s22]))
    lat = np.array([90, 32, -40, -90])
    lon = np.array([23, 203, 383])
    shape = (len(lat), len(lon))
    phi, lam = np.deg2rad(lat[:, None]), np.deg2rad(lon[None, :])
    angular = np.sqrt(15) * np.sin(phi) * np.cos(phi) * (
        c21 * np.cos(lam) + s21 * np.sin(lam)
    ) + np.sqrt(15) / 2 * np.cos(phi) ** 2 * (
        c22 * np.cos(2 * lam) + s22 * np.sin(2 * lam)
    )
    kw = params(*shape)
    for height in (
        np.broadcast_to(np.arange(len(lat))[:, None] / 4, shape),
        np.arange(np.prod(shape)).reshape(shape) / 8,
    ):
        radius = 2 + height
        expected_d = -4 / radius**2 * (1 + 3 * (2 / radius) ** 2 * angular)
        expected_dd = 4 / radius**3 * (2 + 12 * (2 / radius) ** 2 * angular)
        d1 = dd1 = None
        for slab_size, block_size in [(3, 3), (2, 2), (1, 4)]:
            result = list(
                _radial_blocks(
                    m,
                    lat * u.deg,
                    lon * u.deg,
                    height * u.m,
                    **(kw | dict(slab_size=slab_size, block_size=block_size)),
                )
            )
            ids, d, dd, missing = gather(result)
            np.testing.assert_array_equal(ids, np.arange(np.prod(shape)))
            np.testing.assert_array_equal(missing, False)
            np.testing.assert_allclose(d, expected_d.ravel(), atol=5e-15, rtol=0)
            np.testing.assert_allclose(dd, expected_dd.ravel(), atol=5e-15, rtol=0)
            if d1 is not None:
                np.testing.assert_allclose(d, d1, atol=5e-15, rtol=0)
                np.testing.assert_allclose(dd, dd1, atol=5e-15, rtol=0)
            d1, dd1 = d, dd
        if np.all(height == height[:, :1]):
            np.testing.assert_allclose(
                d.reshape(shape)[:, 0], d.reshape(shape)[:, -1], atol=5e-15, rtol=0
            )
            np.testing.assert_allclose(
                dd.reshape(shape)[:, 0], dd.reshape(shape)[:, -1], atol=5e-15, rtol=0
            )


def test_oblate_irregular_pair_is_radial_not_normal():
    lat = np.array([45, -55])
    lon = np.array([30, 10, 160])  # not a complete or ordered ring
    h = np.array([[1, 2, 3], [0.3, 1.2, 2.1]])
    a, f = 2, 0.25
    phi = np.deg2rad(lat[:, None])
    e2 = f * (2 - f)
    prime = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    rho = (prime + h) * np.cos(phi)
    z = (prime * (1 - e2) + h) * np.sin(phi)
    radius = np.hypot(rho, z)
    kw = params(2, 3) | dict(ellipsoid=Ellipsoid("oblate", "Earth", a * u.m, f))
    _, d, dd, _ = gather(
        list(
            _radial_blocks(
                model(),
                lat * u.deg,
                lon * u.deg,
                h * u.m,
                **kw,
            )
        )
    )
    np.testing.assert_allclose(d, (-4 / radius**2).ravel(), atol=2e-15, rtol=0)
    np.testing.assert_allclose(dd, (8 / radius**3).ravel(), atol=2e-15, rtol=0)
    normal = -4 / radius**2 * np.cos(phi - np.arctan2(z, rho))
    assert abs(d[0] - normal[0, 0]) > 1e-3


@pytest.mark.parametrize(
    "change",
    [
        {"mask": [False, True]},
        {"mask": np.ma.array([[False, False]], mask=[[False, True]])},
        {"slab_size": 0},
        {"block_size": False},
        {"frame": "G"},
        {"epoch": "unknown"},
        {"tide_system": "mean-tide"},
    ],
)
def test_invalid_support(change):
    with pytest.raises(ValueError):
        list(
            _radial_blocks(
                model(),
                [0] * u.deg,
                [0, 180] * u.deg,
                0 * u.m,
                **(params(1, 2) | change),
            )
        )


def test_invalid_integer_latitude_even_on_a_masked_slab():
    # abs(-128) overflows int8. A mask cannot validate an invalid grid.
    options = params(1, 1)
    options["mask"][:] = True
    latitude = u.Quantity(np.array([-128], dtype=np.int8), u.deg)
    with pytest.raises(ValueError, match="geometry"):
        list(_radial_blocks(model(), latitude, [0] * u.deg, 0 * u.m, **options))
