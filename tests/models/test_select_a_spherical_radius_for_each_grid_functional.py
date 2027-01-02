"""Independent Cartesian monopole and dipole on explicit grid surfaces."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import Height, VerticalReference

from pygeoid.models import GlobalGravityModel
from pygeoid.models._spherical_grid import _spherical_grid

REF = VerticalReference("ellipsoidal", "F ellipsoid", "zero-tide")
LAT = [0, 45, 90] * u.deg
LON = [30, 390] * u.deg
KW = dict(
    sphere_radius=11 * u.m,
    ellipsoid=Ellipsoid("oblate", "Earth", 10 * u.m, 0.2),
    reference=REF,
    frame="F",
    epoch=Epoch(2451545, scale="tt"),
    tide_system="zero-tide",
    mask=[[False, False], [False, True], [False, False]],
    block_size=1,
)
GM = 4.0
R = 9.0
POT = u.m**2 / u.s**2
ACC = u.m / u.s**2


def model(dipole):
    return GlobalGravityModel(
        name="Control",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=GM * u.m**3 / u.s**2,
        radius=R * u.m,
        coefficients=Harmonics([1, 0.03, 0.04], [0, 0, -0.02])
        if dipole
        else Harmonics([1], [0]),
    )


def expected(height, dipole):
    phi, lam = (np.deg2rad(v.magnitude) for v in (LAT, LON))
    phi, lam = (a.ravel() for a in np.meshgrid(phi, lam, indexing="ij"))
    up = np.stack(
        [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], axis=-1
    )
    # Explicit oblate Cartesian surface at h=0 (a=10 m, b=8 m).
    e2 = 1 - (8 / 10) ** 2
    n = 10 / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    p = n[:, None] * up * [1, 1, 1 - e2]
    if isinstance(height, Height):
        h = np.full(len(phi), height.values.nominal.m_as(u.m))
    else:
        r = 11 + height.m_as(u.m)
        dot = np.sum(p * up, axis=-1)
        h = -dot + np.sqrt(dot**2 + r**2 - np.sum(p * p, axis=-1))
    xyz = p + h[:, None] * up
    r = np.linalg.norm(xyz, axis=-1)
    a = np.array([0.04, -0.02, 0.03]) if dipole else np.zeros(3)
    dot = xyz @ a
    # Fully normalised degree one: V = GM/r + GM R sqrt(3) a.x/r³.
    v = GM / r + GM * R * np.sqrt(3) * dot / r**3
    g = -GM * xyz / r[:, None] ** 3 + GM * R * np.sqrt(3) * (
        a / r[:, None] ** 3 - 3 * dot[:, None] * xyz / r[:, None] ** 5
    )
    channels = dict(
        potential=v,
        inward=-np.sum(g * xyz, axis=-1) / r,
        magnitude=np.linalg.norm(g, axis=-1),
        gradient_x=g[:, 0],
        gradient_y=g[:, 1],
        gradient_z=g[:, 2],
    )
    return xyz, h, r, channels


@pytest.mark.parametrize("dipole", [False, True])
def test_explicit_per_channel_evaluation(dipole):
    m = model(dipole)
    heights = dict(
        potential=2 * u.m,
        inward=1 * u.m,
        magnitude=Height(2 * u.m, REF),
        gradient_x=-1 * u.m,
        gradient_y=0 * u.m,
        gradient_z=1 * u.m,
    )
    out = _spherical_grid(m, LAT, LON, heights=heights, **KW)
    assert tuple(out) == tuple(heights)
    valid = np.logical_not(np.array(KW["mask"]).ravel())
    for channel, height in heights.items():
        result = out[channel]
        surface = result.surface
        xyz, h, radius, channels = expected(height, dipole)
        assert surface.ids == tuple(map(str, range(6)))
        assert surface.shape == (3, 2)
        assert result.samples.ids == surface.ids
        assert result.samples.mask == surface.mask == tuple(~valid)
        np.testing.assert_allclose(
            surface.latitude.m_as(u.deg), LAT.magnitude, atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            surface.longitude.m_as(u.deg), LON.magnitude, atol=1e-13, rtol=0
        )
        # At ~10 m scale a few dozen floating-point ulps allow independent
        # trig, quadratic-root and harmonic evaluation round-off.
        coordinates = surface.sites.xyz.nominal.m_as(u.m).reshape(-1, 3)
        np.testing.assert_allclose(coordinates, xyz[valid], atol=5e-14, rtol=0)
        np.testing.assert_allclose(
            surface.effective_height.active.values.nominal.m_as(u.m),
            h[valid],
            atol=5e-14,
            rtol=0,
        )
        np.testing.assert_allclose(
            surface.geocentric_radius.active.values.nominal.m_as(u.m),
            radius[valid],
            atol=5e-14,
            rtol=0,
        )
        psi = np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1]))
        np.testing.assert_allclose(
            surface.geocentric_latitude.active.values.nominal.m_as(u.rad),
            psi[valid],
            atol=5e-15,
            rtol=0,
        )
        unit = POT if channel == "potential" else ACC
        actual = result.samples.active.values.nominal.m_as(unit)
        np.testing.assert_allclose(actual, channels[channel][valid], atol=5e-14, rtol=0)
        print(
            channel,
            "max coordinate error (m)",
            np.max(abs(coordinates - xyz[valid])),
            "max field error",
            unit,
            np.max(abs(actual - channels[channel][valid])),
        )
        assert surface.surface == (
            "ellipsoid" if isinstance(height, Height) else "sphere"
        )
        if channel == "potential":
            # Connect to the already exposed point evaluation entry point.
            public = m.evaluate_sites(
                surface.sites,
                tide_system=KW["tide_system"],
                mask=[False] * len(surface.sites.ids),
                pole_longitudes={
                    key: surface.local_frames[int(key)].pole_longitude
                    for key in ("4", "5")
                },
            )
            np.testing.assert_allclose(
                public.gravitational_potential.values.nominal.m_as(POT),
                actual,
                atol=5e-14,
                rtol=0,
            )
    # Radial and ellipsoidal height choices do not describe the same surface.
    assert not np.allclose(
        out["potential"].surface.geocentric_radius.active.values.nominal.magnitude,
        out["magnitude"].surface.geocentric_radius.active.values.nominal.magnitude,
    )


def test_all_missing_and_invalid():
    m = model(False)
    all_missing = _spherical_grid(
        m,
        LAT,
        LON,
        heights={"potential": 0 * u.m},
        **(KW | {"mask": np.ones((3, 2), bool)}),
    )
    assert all_missing["potential"].surface.sites is None
    assert all(all_missing["potential"].samples.mask)
    for change in (
        {"heights": {"potential": -11 * u.m}},
        {"heights": {"potential": [0, 1] * u.m}},
        {
            "heights": {
                "potential": Height(
                    0 * u.m, VerticalReference("orthometric", "geoid", "zero-tide")
                )
            }
        },
        {"heights": {"unspecified": 0 * u.m}},
        {"sphere_radius": 0 * u.m},
        {"tide_system": "mean-tide"},
        {"mask": np.ones((2, 3), bool)},
        {"block_size": 0},
    ):
        with pytest.raises(ValueError):
            _spherical_grid(
                m, LAT, LON, **(KW | {"heights": {"potential": 0 * u.m}} | change)
            )
