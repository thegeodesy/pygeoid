from importlib import import_module

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._rectangular_field import _rectangular_field


@pytest.fixture
def setup():
    model = GravityModel(
        name="Monopole",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=12 * u.m**3 / u.s**2,
        radius=3 * u.m,
        coefficients=Harmonics([1], [0]),
    )
    kwargs = dict(
        ellipsoid=Ellipsoid("S", "Earth", 3 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
        tide_system="zero-tide",
    )
    return model, kwargs


@pytest.mark.parametrize("varying", [False, True])
def test_subdivision_identity_and_physics(setup, varying, monkeypatch):
    model, kw = setup
    lat = np.array([90.0, 30.0, -90.0])
    lon = np.array([0.0, 90.0, 180.0, 360.0])
    h = np.arange(12).reshape(3, 4) / 8 if varying else 0.5
    # Duplicate seam coordinates are not duplicate node IDs. Independent
    # spherical monopole formula gives potential, radial acceleration.
    mask = np.zeros((3, 4), bool)
    mask[0, 3] = True
    mask[2, 1] = True
    expected_h = np.broadcast_to(h, mask.shape).ravel()
    expected_p = 12 / (3 + expected_h)
    expected_g = 12 / (3 + expected_h) ** 2

    module = import_module("pygeoid.models._rectangular_field")
    original = module.paired_sites

    def check_paired(labels, latitude, longitude, height, **kwargs):
        i, j = np.divmod(np.array(labels, dtype=int), len(lon))
        np.testing.assert_array_equal(latitude.m_as(u.deg), lat[i])
        np.testing.assert_array_equal(longitude.m_as(u.deg), lon[j])
        np.testing.assert_array_equal(height.m_as(u.m), expected_h[i * len(lon) + j])
        return original(labels, latitude, longitude, height, **kwargs)

    monkeypatch.setattr(module, "paired_sites", check_paired)

    def gather(block_size):
        ids, p, g, flags = [], [], [], []
        for idx, field, missing in _rectangular_field(
            model,
            lat * u.deg,
            lon * u.deg,
            h * u.m,
            **kw,
            mask=mask,
            block_size=block_size,
        ):
            assert 0 < len(idx) <= block_size
            samples = field.field.samples.rows
            assert samples.ids == tuple(map(str, idx))
            assert field.inward.ids == samples.ids
            np.testing.assert_array_equal(samples.mask, missing)
            np.testing.assert_array_equal(field.inward.mask, missing)
            ids.extend(idx)
            p.extend(samples.values.nominal.m_as(u.m**2 / u.s**2))
            g.extend(field.inward.values.nominal.m_as(u.m / u.s**2))
            flags.extend(missing)
        return np.array(ids), np.array(p), np.array(g), np.array(flags)

    full = gather(12)
    # Compare each block pattern: within row, row-sized, across row.
    for size in (1, 3, 4, 5):
        split = gather(size)
        np.testing.assert_array_equal(split[0], np.arange(12))
        np.testing.assert_array_equal(split[3], mask.ravel())
        np.testing.assert_allclose(split[1], full[1], rtol=2e-14, atol=0)
        np.testing.assert_allclose(split[2], full[2], rtol=2e-14, atol=0)
        np.testing.assert_allclose(split[1], expected_p, rtol=2e-14, atol=0)
        np.testing.assert_allclose(split[2], expected_g, rtol=2e-14, atol=0)
    with pytest.raises(ValueError):
        list(
            _rectangular_field(
                model,
                lat * u.deg,
                lon * u.deg,
                [1, 2] * u.m,
                **kw,
                mask=mask,
                block_size=3,
            )
        )


def test_bounded_lazy_paired_support(setup, monkeypatch):
    model, kw = setup
    module = import_module("pygeoid.models._rectangular_field")
    original = module.paired_sites
    calls = []

    def paired(labels, latitude, longitude, height, **kwargs):
        calls.append((tuple(labels), latitude.shape, longitude.shape, height.shape))
        return original(labels, latitude, longitude, height, **kwargs)

    def reject_mesh(*args, **kwargs):
        raise AssertionError("full mesh must not be allocated")

    monkeypatch.setattr(module, "paired_sites", paired)
    monkeypatch.setattr(module.np, "meshgrid", reject_mesh)
    lat = np.linspace(90, -90, 900)
    lon = np.linspace(-180, 180, 1001)
    # The mask is caller-supplied. The iterator must not create site arrays
    # proportional to the 900900-node rectangle.
    mask = np.zeros((len(lat), len(lon)), bool)
    it = _rectangular_field(
        model, lat * u.deg, lon * u.deg, 0 * u.m, **kw, mask=mask, block_size=7
    )
    assert not calls
    for expected in (np.arange(7), np.arange(7, 14)):
        ids, _, _ = next(it)
        np.testing.assert_array_equal(ids, expected)
    it.close()
    assert len(calls) == 2
    for labels, *shapes in calls:
        assert len(labels) == 7
        assert shapes == [(7,), (7,), (7,)]
