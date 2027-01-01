import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing.heights import Height, HeightOffset, VerticalReference

from pygeoid.models._topographic_samples import (
    _resolve_computation_heights,
    _topographic_samples,
)

IDS = ("sea", "depression", "land", "missing")
TARGET = VerticalReference("ellipsoidal", "frame ellipsoid", "zero-tide")
GEOID = VerticalReference("orthometric", "declared geoid", "zero-tide")


def _terrain():
    samples, mask = _topographic_samples(
        [0, 1] * u.deg,
        [0, 1, 2] * u.deg,
        [[-100, -20, 50], [0, 10, 0]] * u.m,
        [0, 0, 0, 1] * u.deg,
        [0, 1, 2, 2] * u.deg,
        registration="node",
        periodic=False,
        missing=[[False, False, False], [False, False, True]],
    )
    return IDS, samples, GEOID, mask


def _geoid(mask=(False, False, False, False)):
    return (
        IDS,
        HeightOffset(GEOID, TARGET, [30, -3, 10, 99] * u.m, "synthetic separation"),
        mask,
    )


def test_effective_surface_and_ocean_policy():
    topography = _terrain()
    kw = dict(
        policy="topography",
        target=TARGET,
        topography=topography,
        offset=5 * u.m,
        geoid=_geoid(),
    )
    signed = _resolve_computation_heights(IDS, surface="signed", **kw)
    # h = H + N + offset independently at each valid cell. The negative
    # ocean depth is not silently replaced by the geoid surface.
    assert signed.reference == TARGET and signed.samples.ids == IDS
    assert signed.surface == "signed" and signed.samples.mask == (
        False,
        False,
        False,
        True,
    )
    np.testing.assert_array_equal(
        signed.samples.values.nominal.m_as(u.m)[:3], [-65, -18, 65]
    )
    sea = _resolve_computation_heights(
        IDS, surface="ocean-surface", ocean=[True, False, False, True], **kw
    )
    # Only explicitly ocean cells use H=0; the land depression stays negative.
    np.testing.assert_array_equal(
        sea.samples.values.nominal.m_as(u.m)[:3], [35, -18, 65]
    )
    assert sea.samples.mask == signed.samples.mask
    missing = _resolve_computation_heights(
        IDS, surface="signed", **(kw | {"geoid": _geoid((False, False, True, False))})
    )
    assert missing.samples.mask == (False, False, True, True)
    assert missing.samples.active.ids == IDS[:2]


def test_ellipsoid_fixed_and_invalid_offsets():
    z = _resolve_computation_heights(IDS, policy="ellipsoid", target=TARGET)
    np.testing.assert_array_equal(z.samples.values.nominal.m_as(u.m), np.zeros(4))
    fixed = Height(-7 * u.m, TARGET)
    h = _resolve_computation_heights(IDS, policy="fixed", target=TARGET, fixed=fixed)
    np.testing.assert_array_equal(h.samples.values.nominal.m_as(u.m), [-7] * 4)
    with pytest.raises(ValueError, match="additional offset"):
        _resolve_computation_heights(
            IDS, policy="fixed", target=TARGET, fixed=fixed, offset=1 * u.m
        )
    terrain = _terrain()
    kw = dict(
        policy="topography",
        target=TARGET,
        topography=terrain,
        offset=5 * u.m,
        surface="signed",
    )
    with pytest.raises(ValueError, match="datum"):
        _resolve_computation_heights(IDS, **kw)
    converted = (terrain[0], terrain[1], TARGET, terrain[3])
    r = _resolve_computation_heights(
        IDS, **(kw | {"topography": converted, "offset": [1, 2, 3, 4] * u.m})
    )
    np.testing.assert_array_equal(
        r.samples.values.nominal.m_as(u.m)[:3], [-99, -18, 53]
    )
    with pytest.raises(ValueError, match="duplicate"):
        _resolve_computation_heights(
            IDS, geoid=_geoid(), **(kw | {"topography": converted})
        )
    wrong = VerticalReference("orthometric", "different datum", "zero-tide")
    with pytest.raises(ValueError, match="datum"):
        _resolve_computation_heights(
            IDS,
            geoid=(
                IDS,
                HeightOffset(wrong, TARGET, [1] * 4 * u.m, "wrong"),
                (False,) * 4,
            ),
            **kw,
        )
    with pytest.raises(ValueError, match="datum"):
        _resolve_computation_heights(
            IDS, geoid=(IDS[::-1], _geoid()[1], (False,) * 4), **kw
        )
    with pytest.raises(ValueError, match="mask"):
        _resolve_computation_heights(
            IDS, geoid=_geoid(), **(kw | {"surface": "ocean-surface"})
        )
