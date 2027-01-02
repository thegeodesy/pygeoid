"""Independent raster-minus-harmonic controls on common labelled sites."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models._height_comparison import _HeightConvention
from pygeoid.models._height_expansion import HeightExpansion
from pygeoid.models._relief_contrast import _relief_contrast
from pygeoid.models._topography_surface import TopographySurface

D = 1 / 60
REF = VerticalReference("orthometric", "synthetic geoid", "zero-tide")
ELL = Ellipsoid("sphere", "Earth", 2 * u.m, 0)
CONVENTION = _HeightConvention(ELL, REF, "F", "geodetic", "ice-surface")


def _tile(latitude=(0, D), heights=((0, 200), (400, 600))):
    return TopographySurface(
        np.array(latitude) * u.deg,
        [0, D] * u.deg,
        np.array(heights) * u.cm,
        np.zeros((2, 2), bool),
        "gridline",
        "none",
        REF,
        "raster",
        "ice-surface",
    )


def _harmonic(ids, lat, lon, missing):
    model = HeightExpansion(
        name="harmonic",
        coefficients=Harmonics([250], [0]),
        normalisation="4pi",
        unit=u.cm,
        ellipsoid=ELL,
        reference=REF,
        surface="ice-surface",
        frame="F",
        epoch=None,
    )
    return model.evaluate(
        lat * u.deg,
        lon * u.deg,
        ids=ids,
        latitude_kind="geodetic",
        ellipsoid=ELL,
        reference=REF,
        frame="F",
        surface="ice-surface",
        epoch=None,
        missing=missing,
    )


def _contrast(terrain, harmonic, ids, lat, lon, **changes):
    return _relief_contrast(
        terrain,
        harmonic,
        **(
            dict(
                ids=ids,
                latitude=lat * u.deg,
                longitude=lon * u.deg,
                coverage=ids,
                terrain_convention=CONVENTION,
                terrain_origin="synthetic geoid",
                harmonic_origin="synthetic geoid",
            )
            | changes
        ),
    )


def test_independent_values_labels_and_coverage():
    ids = ("mid", "zero", "gap", "harmonic-gap")
    lat = np.array([D / 2, 0, D / 2, D])
    lon = np.array([D / 2, 0, D / 2, D])
    terrain = _tile().sample(
        lat * u.deg, lon * u.deg, missing=[False, False, True, False]
    )
    order = [3, 2, 0, 1]
    harmonic = _harmonic(
        tuple(ids[i] for i in order),
        lat[order],
        lon[order],
        [True, False, False, False],
    )
    result = _contrast(terrain, harmonic, ids, lat, lon)
    r = result.comparison
    assert r.ids == ids and result.coverage == ids
    assert r.terrain_source == "raster" and r.harmonic_source == "harmonic"
    assert result.terrain is terrain and result.harmonic is harmonic
    assert result.height_origin == "synthetic geoid"
    assert result.harmonic.expansion.unit == u.cm
    # Centre average (0+2+4+6)/4=3 m; observed zero remains zero.
    # C00=250 cm gives 2.5 m, without a gravity factor.
    assert r.terrain.mask == (False, False, True, False)
    assert r.harmonic.mask == (False, False, False, True)
    assert r.residual.mask == (False, False, True, True)
    np.testing.assert_allclose(
        r.residual.active.values.nominal.m_as(u.m), [0.5, -2.5], atol=1e-14, rtol=0
    )
    assert r.terrain.values.nominal.m_as(u.m)[1] == 0
    for changes in (
        {"terrain_origin": "different"},
        {"coverage": ids[:-1]},
        {
            "terrain_convention": CONVENTION._replace(
                reference=VerticalReference("orthometric", "other", "zero-tide")
            )
        },
    ):
        with pytest.raises(ValueError):
            _contrast(terrain, harmonic, ids, lat, lon, **changes)
    with pytest.raises(ValueError, match="reference"):
        _contrast(
            terrain._replace(
                reference=VerticalReference("ellipsoidal", "other", "zero-tide")
            ),
            harmonic,
            ids,
            lat,
            lon,
        )


def test_pole_meridian_alignment_and_ambiguity():
    tile = _tile((90 - D, 90), ((0, 200), (400, 400)))
    ids = ("pole-a", "pole-b")
    lat = np.array([90.0, 90.0])
    lon = np.array([0.0, D])
    terrain = tile.sample(lat * u.deg, lon * u.deg, missing=[False, False])
    harmonic = _harmonic(ids[::-1], lat[::-1], lon[::-1], [False, False])
    r = _contrast(terrain, harmonic, ids, lat, lon).comparison
    np.testing.assert_allclose(
        r.residual.values.nominal.magnitude, [1.5, 1.5], atol=1e-14, rtol=0
    )
    # Identical pole meridian twice, including a full-turn alias, cannot
    # establish separate physical query identities in this strict contrast.
    duplicate = np.array([0.0, 360.0])
    repeated = _harmonic(ids, lat, duplicate, [False, False])
    with pytest.raises(ValueError, match="Ambiguous pole"):
        _contrast(terrain, repeated, ids, lat, duplicate)
    # Distinct meridians with swapped labels are not silently realigned.
    wrong = _harmonic(ids, lat, lon[::-1], [False, False])
    with pytest.raises(ValueError, match="Mismatched coordinates"):
        _contrast(terrain, wrong, ids, lat, lon)
