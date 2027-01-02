"""Planetary constants are explicit and independent of the length unit."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from pygeoid.models import GravityModel
from pygeoid.models._body_field import _body_field


def _inputs():
    model = dict(
        name="synthetic field",
        body="Synthetic",
        frame="body axes",
        tide_system=None,
        coefficients=Harmonics([1, 0, 0], [0, 0, 0.1]),
    )
    coordinates = dict(
        block_size=1,
        ids=["oblique", "expansion boundary"],
        latitude=[30, -20] * u.deg,
        longitude=[40, 120] * u.deg,
        vertical=[3, 2] * u.km,
        latitude_kind="planetocentric",
        longitude_direction="east",
        ellipsoid=Ellipsoid("reference", "Synthetic", 1.5 * u.km, 0.1),
        frame="body axes",
        epoch=Epoch(2451545, scale="tt"),
        spin=0 * u.rad / u.s,
        observables=("gravitational_potential", "total_gravity", "radial_inward"),
    )
    return model, coordinates


def test_equivalent_planetary_units():
    model, coords = _inputs()
    # Synthetic GM and expansion radius, independent of the ellipsoid.
    # Fully normalised degree-one sine harmonic is sqrt(3)*y/r.
    gm, radius = 8e9, 2000
    phi = np.deg2rad([30, -20])
    lon = np.deg2rad([40, 120])
    r = np.array([3000, 2000])
    direction = np.column_stack(
        (np.cos(phi) * np.cos(lon), np.cos(phi) * np.sin(lon), np.sin(phi))
    )
    y = r * direction[:, 1]
    # V = GM/r + k*y/r^3, with k=GM*R*sqrt(3)*S11.
    k = gm * radius * np.sqrt(3) * 0.1
    potential = gm / r + k * y / r**3
    gradient = -gm * direction / r[:, None] ** 2 + k / r[:, None] ** 3 * (
        np.array([0, 1, 0]) - 3 * direction[:, 1, None] * direction
    )
    expected = {
        "gravitational_potential": (potential, u.m**2 / u.s**2),
        "total_gravity": (np.linalg.norm(gradient, axis=1), u.m / u.s**2),
        "radial_inward": (-np.sum(gradient * direction, axis=1), u.m / u.s**2),
    }
    results = []
    for length, constant, distance, axis in (
        (u.km, 8, [3, 2], 1.5),
        (u.m, gm, [3000, 2000], 1500),
    ):
        m = GravityModel(
            **model,
            gm=constant * length**3 / u.s**2,
            radius=radius * u.m if length == u.m else 2 * u.km,
        )
        sites, _, _, _, out = _body_field(
            m,
            **(
                coords
                | {
                    "vertical": distance * length,
                    "ellipsoid": Ellipsoid(
                        "reference", "Synthetic", axis * length, 0.1
                    ),
                }
            ),
        )
        assert sites.body == "Synthetic" and sites.frame == "body axes"
        assert m.gm.m_as(u.m**3 / u.s**2) == gm
        assert m.radius.m_as(u.m) == radius
        np.testing.assert_allclose(
            sites.xyz.nominal.m_as(u.m).reshape(-1, 3),
            r[:, None] * direction,
            rtol=2e-15,
            atol=0,
        )
        for key, (value, unit) in expected.items():
            np.testing.assert_allclose(
                out[key].values.nominal.m_as(unit), value, rtol=3e-14, atol=0
            )
        results.append(out)
    for key, (_, unit) in expected.items():
        np.testing.assert_allclose(
            results[0][key].values.nominal.m_as(unit),
            results[1][key].values.nominal.m_as(unit),
            rtol=3e-14,
            atol=0,
        )


def test_explicit_body_gm_and_origin_are_required():
    model, coords = _inputs()
    with pytest.raises(TypeError, match="gm"):
        GravityModel(**model, radius=2 * u.km)
    with pytest.raises(TypeError, match="body"):
        GravityModel(
            **{k: v for k, v in model.items() if k != "body"},
            gm=8 * u.km**3 / u.s**2,
            radius=2 * u.km,
        )
    m = GravityModel(**model, gm=8 * u.km**3 / u.s**2, radius=2 * u.km)
    with pytest.raises(ValueError, match="physical convention"):
        _body_field(
            m, **(coords | {"ellipsoid": Ellipsoid("other", "Other", 1.5 * u.km, 0.1)})
        )
    earth = GravityModel(
        **(model | {"body": "Earth"}), gm=8 * u.km**3 / u.s**2, radius=2 * u.km
    )
    with pytest.raises(ValueError, match="non-Earth"):
        _body_field(
            earth,
            **(coords | {"ellipsoid": Ellipsoid("earth", "Earth", 1.5 * u.km, 0.1)}),
        )
