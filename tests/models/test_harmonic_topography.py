"""Synthetic source-identified height controls, independent of gravity."""

from dataclasses import replace
from decimal import Decimal, localcontext
from inspect import signature
from math import factorial, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics, harmonic_size, synthesis
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models import HarmonicTopography
from pygeoid.models._height_comparison import _HeightConvention, _PairedHeights
from pygeoid.models._model import GravityModel
from pygeoid.models._topography_surface import TopographySurface

ELL = Ellipsoid("oblate", "Earth", 10 * u.m, 0.2)
REF = VerticalReference("orthometric", "synthetic geoid", "zero-tide")
DECL = dict(
    ellipsoid=ELL,
    reference=REF,
    frame="F",
    epoch=None,
    surface_kind="ice-surface",
    coverage="global",
    height_origin="synthetic geoid",
)


def model(coefficients, **changes):
    return HarmonicTopography(
        **(
            dict(
                coefficients=coefficients,
                unit=u.cm,
                normalisation="4pi",
                source_identity="synthetic coefficients",
            )
            | DECL
            | changes
        )
    )


def evaluate(m, lat, lon, **changes):
    return m.evaluate(
        lat * u.deg,
        lon * u.deg,
        **(
            dict(
                degree=m.available_degree,
                ids=tuple(map(str, range(len(lat)))),
                latitude_kind="geocentric",
                block_size=2,
                missing=[False] * len(lat),
            )
            | DECL
            | changes
        ),
    )


def test_one_mode_and_both_poles():
    m = model(Harmonics([0, 4, 0], [0, 0, 0]))
    lat = np.array([90.0, -90.0, 45.0, 0.0, 15.0])
    lon = np.array([25.0, 80.0, 125.0, 220.0, 40.0])
    y = evaluate(
        m,
        lat,
        lon,
        latitude_kind="geodetic",
        missing=[False, False, False, False, True],
    )
    # P_10 = sqrt(3) sin(psi); psi at the zero-height oblate ellipsoid.
    psi = np.arctan2(0.8**2 * np.sin(np.deg2rad(lat)), np.cos(np.deg2rad(lat)))
    expected = 0.04 * sqrt(3) * np.sin(psi)
    expected[-1] = np.nan
    np.testing.assert_allclose(y.height.m_as(u.m), expected, atol=2e-16, rtol=0)
    assert y.model is m and y.degree == 1
    assert y.model.unit == u.cm and y.model.coverage == "global"
    assert y.model.height_origin == "synthetic geoid"
    assert (
        y.model.reference is REF and y.model.source_identity == "synthetic coefficients"
    )
    assert y.ids == ("0", "1", "2", "3", "4")
    assert y.missing.tolist() == [False, False, False, False, True]
    assert y.height.units == u.m
    # Changing radius only has no influence on an angular height series.
    other = Ellipsoid("other", "Earth", 100 * u.m, 0.2)
    yy = evaluate(
        replace(m, ellipsoid=other),
        lat,
        lon,
        ellipsoid=other,
        latitude_kind="geodetic",
        missing=y.missing,
    )
    np.testing.assert_array_equal(y.height.magnitude, yy.height.magnitude)


def test_2250_signed_sectorial_degree_control():
    n = 2250
    c, s = np.zeros((2, harmonic_size(n)))
    c[-1], s[-1] = -2.0, 3.0
    m = model(Harmonics(c, s))
    lat = np.array([0.0, 0.0, 90.0, -90.0])
    lon = np.array([0.0, 90 / n, 40.0, 130.0])
    # Explicit capability floor, not a silent truncation or a fallback model.
    if "extended_degree" not in signature(synthesis).parameters:
        with pytest.raises(NotImplementedError, match="foundation"):
            evaluate(m, lat, lon)
    else:
        with localcontext() as ctx:
            ctx.prec = 80
            p = float(
                Decimal(2 * (2 * n + 1) * factorial(2 * n)).sqrt()
                / Decimal(2**n * factorial(n))
            )
        expected = np.array([-0.02 * p, 0.03 * p, 0.0, 0.0])
        np.testing.assert_allclose(
            evaluate(m, lat, lon).height.magnitude, expected, atol=0, rtol=5e-11
        )
        # Actual bounded rectangular route, degree and node labels retained.
        blocks = list(
            m.rectangular(
                [0.0, 90.0, -90.0] * u.deg,
                [0.0] * u.deg,
                degree=n,
                missing=[[False], [False], [False]],
                block_size=2,
                **DECL,
            )
        )
        assert [b.degree for b in blocks] == [n, n]
        np.testing.assert_allclose(
            np.concatenate([b.block.height.magnitude for b in blocks]),
            [-0.02 * p, 0.0, 0.0],
            atol=0,
            rtol=5e-11,
        )
    # Requesting a smaller available degree excludes (does not replace) the mode.
    np.testing.assert_array_equal(
        evaluate(m, lat, lon, degree=2190).height.magnitude, 0.0
    )
    with pytest.raises(ValueError, match="available"):
        evaluate(m, lat, lon, degree=n + 1)


def test_direct_comparison_and_raster_interpolation_distinct():
    m = model(Harmonics([250], [0]))
    d = 1 / 60
    tile = TopographySurface(
        [0, d] * u.deg,
        [0, d] * u.deg,
        [[0, 2], [4, 6]] * u.m,
        np.zeros((2, 2), bool),
        "gridline",
        "none",
        REF,
        "tile",
        "ice-surface",
    )
    lat, lon = np.array([d / 2, 0.0]), np.array([d / 2, 0.0])
    raster = tile.sample(lat * u.deg, lon * u.deg, missing=[False, False])
    np.testing.assert_allclose(raster.heights.magnitude, [3.0, 0.0], atol=1e-14)
    pred = evaluate(m, lat, lon, ids=("mid", "zero"), latitude_kind="geodetic")
    convention = _HeightConvention(ELL, REF, "F", "geodetic", "ice-surface")
    terrain = _PairedHeights(
        ("zero", "mid"),
        lat[::-1] * u.deg,
        lon[::-1] * u.deg,
        raster.heights[::-1],
        raster.missing[::-1],
    )
    kw = dict(
        convention=convention,
        source="tile",
        height_origin=DECL["height_origin"],
        coverage="global",
    )
    result = pred.compare(terrain, **kw)
    assert result.ids == ("zero", "mid")
    assert result.harmonic_source == m.source_identity
    np.testing.assert_allclose(
        result.residual.values.nominal.magnitude, [-2.5, 0.5], atol=1e-14
    )
    for bad in (
        terrain._replace(ids=("zero", "elsewhere")),
        terrain._replace(longitude=[0, 1] * u.deg),
    ):
        with pytest.raises(ValueError, match="Mismatch"):
            pred.compare(bad, **kw)
    for change in (
        {"height_origin": "different"},
        {"coverage": "regional"},
        {"convention": convention._replace(frame="other")},
    ):
        with pytest.raises(ValueError, match="Incompatible"):
            pred.compare(terrain, **(kw | change))
    # Existing rectangular relief function route at low degree.
    (b,) = m.rectangular(
        [0.0] * u.deg, [0.0] * u.deg, degree=0, missing=[[False]], **DECL
    )
    data = _PairedHeights(("0",), [0] * u.deg, [0] * u.deg, [3] * u.m, [False])
    r = b.compare(data, **kw)
    assert r.row.tolist() == [0] and r.column.tolist() == [0]
    assert r.residual.values.nominal.magnitude.tolist() == [0.5]


def test_explicit_declaration_and_support_guards():
    m = model(Harmonics([1], [0]))
    for change in (
        {"degree": 1},
        {"degree": True},
        {"coverage": "regional"},
        {"height_origin": "an ellipsoid"},
        {"frame": "G"},
        {"reference": VerticalReference("orthometric", "other", "zero-tide")},
        {"surface_kind": "bedrock"},
        {"missing": [0]},
        {"latitude_kind": "inferred"},
        {"block_size": 0},
    ):
        with pytest.raises(ValueError):
            evaluate(m, np.array([0.0]), np.array([0.0]), **change)
    for change in (
        {"unit": u.m**2 / u.s**2},
        {"normalisation": "unnormalised"},
        {"coverage": "regional"},
        {"source_identity": ""},
    ):
        with pytest.raises(ValueError):
            model(Harmonics([1], [0]), **change)
    with pytest.raises(TypeError, match="not a gravity"):
        model(
            GravityModel(
                name="gravity",
                body="Earth",
                coefficients=Harmonics([1], [0]),
                gm=1 * u.m**3 / u.s**2,
                radius=2 * u.m,
                tide_system="zero-tide",
            )
        )
