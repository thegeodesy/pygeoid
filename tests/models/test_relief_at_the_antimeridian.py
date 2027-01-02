"""Analytic bilinear controls on either side of the antimeridian."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models._topographic_samples import _topographic_samples
from pygeoid.models._topography_surface import TopographySurface


@pytest.mark.parametrize("reverse", [False, True])
def test_cyclic_nonconstant_nodes_and_duplicate_seam(reverse):
    y = np.array([-2, 2])
    x = np.array([-180, -90, 0, 90, 180])
    z = np.array([[2, 6, 16, -2, 2], [10, 14, 24, 6, 10]], dtype=float)
    mask = np.zeros(z.shape, bool)
    if reverse:
        y, x, z, mask = y[::-1], x[::-1], z[::-1, ::-1], mask[::-1, ::-1]
    kwargs = dict(registration="node", periodic=True, missing=mask)
    phi = np.array([-1, -1, -1, -1, -1, -1, -2])
    lam = np.array([157.5, -202.5, -157.5, 202.5, 180, -180, -157.5])

    def sample():
        return _topographic_samples(
            y * u.deg, x * u.deg, z * u.m, phi * u.deg, lam * u.deg, **kwargs
        )

    # Latitude weight 1/4 yields values 0,4,8 at x=90,180,-90.
    # Longitude weights 3/4 and 1/4 then give 3 and 5 respectively.
    # Seam itself uses exactly 4; lower row at -157.5 gives 3.
    h, missing = sample()
    np.testing.assert_array_equal(h.m_as(u.m), [3, 3, 5, 5, 4, 4, 3])
    assert not missing.any()
    # The high-latitude neighbour at -90 has positive weight for the
    # negative-side interior, but zero weight at the seam and lower row.
    mask[0 if reverse else 1, 3 if reverse else 1] = True
    z[mask] = np.nan
    h, missing = sample()
    np.testing.assert_array_equal(
        missing, [False, False, True, True, False, False, False]
    )
    np.testing.assert_array_equal(h.m_as(u.m), [3, 3, np.nan, np.nan, 4, 4, 3])


def test_inconsistent_duplicate_seam_refused():
    with pytest.raises(ValueError, match="seam"):
        _topographic_samples(
            [-1, 1] * u.deg,
            [-180, 0, 180] * u.deg,
            [[1, 2, 3], [4, 5, 4]] * u.m,
            [0] * u.deg,
            [180] * u.deg,
            registration="node",
            periodic=True,
            missing=np.zeros((2, 3), bool),
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_unwrapped_pixel_centres_at_dateline(reverse):
    # One arcminute spacing, east-positive unwrapped centres on either
    # side of 180 degrees. Pixel edges are not interpolation nodes.
    d = 1 / 60
    y = np.array([-d / 2, d / 2])
    x = np.array([180 - d / 2, 180 + d / 2])
    z = np.array([[-400, 800], [0, 1200]], dtype=float)
    mask = np.zeros((2, 2), bool)
    ref = VerticalReference("orthometric", "synthetic geoid", None)

    def tile():
        yy, xx, zz, mm = (
            (y[::-1], x[::-1], z[::-1, ::-1], mask[::-1, ::-1])
            if reverse
            else (y, x, z, mask)
        )
        return TopographySurface(
            yy * u.deg,
            xx * u.deg,
            zz * u.cm,
            mm,
            "pixel",
            "none",
            ref,
            "synthetic",
            "ice-surface",
        )

    lat = np.array([-d / 4, -d / 2, -d / 4, -d / 4, -d / 4])
    lon = np.array([180, 180, x[0], -180, 180 + d * 0.75])
    absent = [False] * 5
    result = tile().sample(lat * u.deg, lon * u.deg, missing=absent)
    # a=1/4, b=1/2 gives (3/8,1/8,3/8,1/8) on the
    # lower-left, upper-left, lower-right, upper-right nodes.
    # The first row y=-d/2 has a=0; left edge has b=0.
    # At longitude 180 floating subtraction can lose a few 1e-12 of
    # relative cell fraction; 2e-10 m covers that at this height scale.
    expected = [3, 2, -3, np.nan, np.nan]
    np.testing.assert_allclose(result.heights.m_as(u.m), expected, atol=2e-10, rtol=0)
    assert result.missing.tolist() == [False, False, False, True, True]
    assert result.cells.tolist() == [[0, 0], [0, 0], [0, 0], [-1, -1], [-1, -1]]
    assert result.reference == ref and result.source_identity == "synthetic"
    assert result.surface_kind == "ice-surface"
    # Upper-right missing: only interior has a positive weight on it.
    mask[1, 1] = True
    z[1, 1] = np.nan
    result = tile().sample(lat * u.deg, lon * u.deg, missing=absent)
    assert result.missing.tolist() == [True, False, False, True, True]
    np.testing.assert_allclose(
        result.heights.m_as(u.m), [np.nan, 2, -3, np.nan, np.nan], atol=2e-10, rtol=0
    )
    assert result.cells[0].tolist() == [0, 0]
    # Pixel samples cannot declare a duplicate node seam.
    with pytest.raises(ValueError):
        TopographySurface(
            y * u.deg,
            x * u.deg,
            z * u.cm,
            mask,
            "pixel",
            "duplicate",
            ref,
            "synthetic",
            "ice-surface",
        )
