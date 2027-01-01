import numpy as np
import pytest
from thegeodesy import u

from pygeoid.io._topography_nodes import _topography_nodes
from pygeoid.models._topographic_samples import _topographic_samples


def test_registration():
    kw = dict(vertical_reference="geoid", seam="none")
    y, x = _topography_nodes(
        [1, 1 - 2 / 60, 2, 2 + 2 / 60] * u.deg,
        (3, 3),
        [-1, 1] * u.arcmin,
        registration="gridline",
        **kw,
    )
    np.testing.assert_allclose(y.magnitude, [1, 1 - 1 / 60, 1 - 2 / 60], atol=2e-15)
    p, q = _topography_nodes(
        [1, 1 - 2 / 60, 2, 2 + 2 / 60] * u.deg,
        (2, 2),
        [-1, 1] * u.arcmin,
        registration="pixel",
        **kw,
    )
    np.testing.assert_allclose(p.magnitude, [1 - 0.5 / 60, 1 - 1.5 / 60], atol=2e-15)
    h, mask = _topographic_samples(
        y,
        x,
        np.arange(9).reshape(3, 3) * u.m,
        y[1:2],
        x[1:2],
        registration="node",
        periodic=False,
        missing=np.zeros((3, 3), bool),
    )
    assert h.magnitude.tolist() == [4] and not mask.any()
    with pytest.raises(ValueError, match="extent"):
        _topography_nodes(
            [1, 0, 2, 3] * u.deg, (2, 2), [-1, 1] * u.arcmin, registration="pixel", **kw
        )


def test_reject_missing_edges_and_out_of_range_pixels():
    b = [0, 2 / 60, 0, 2 / 60]
    kw = dict(
        shape=(2, 2),
        spacing=[1, 1] * u.arcmin,
        registration="pixel",
        vertical_reference="geoid",
        seam="none",
    )
    for bounds in [
        u.Quantity(np.ma.array(b, mask=[1, 0, 0, 0]), u.deg),
        np.array(b, complex) * u.deg,
        [90 - 1.75 / 60, 90 + 0.25 / 60, 0, 2 / 60] * u.deg,
    ]:
        with pytest.raises(ValueError):
            _topography_nodes(bounds, **kw)


def test_periodic_registration_and_masked_seam():
    y, x = _topography_nodes(
        [0, 1 / 60, 180, -180] * u.deg,
        (2, 21601),
        [1, -1] * u.arcmin,
        registration="gridline",
        vertical_reference="geoid",
        seam="duplicate",
    )
    heights = np.ones((2, len(x))) * u.m
    missing = np.zeros(heights.shape, dtype=bool)
    missing[0, [0, -1]] = True
    h, mask = _topographic_samples(
        y,
        x,
        heights,
        [0, 1 / 60] * u.deg,
        [-180, 180] * u.deg,
        registration="node",
        periodic=True,
        missing=missing,
    )
    assert mask.tolist() == [True, False] and np.isnan(h.magnitude[0])
    assert h[1] == 1 * u.m
