"""Independent paired and bounded block relief comparison controls."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models import ModelSource
from pygeoid.models._harmonic_heights import (
    _harmonic_heights,
    _rectangular_harmonic_heights,
)
from pygeoid.models._height_comparison import (
    _height_block_comparison,
    _height_comparison,
    _HeightConvention,
    _PairedHeights,
)
from pygeoid.models._topographic_samples import _topographic_samples

ELL = Ellipsoid("oblate", "Earth", 3 * u.m, 0.2)
REF = VerticalReference("orthometric", "declared geoid", "zero-tide")
CONVENTION = _HeightConvention(ELL, REF, "F", "geodetic", "signed")
SOURCE = ModelSource("synthetic relief", "a" * 64)
DECL = dict(
    terrain_convention=CONVENTION,
    harmonic_convention=CONVENTION,
    terrain_source="synthetic terrain",
    harmonic_source=SOURCE,
)


def test_paired_labels_units_and_signed_residuals():
    ids = ("middle", "zero", "high", "gap")
    lat = np.array([0.5, 0, 1, 2]) * u.deg
    lon = np.array([1, 0, 2, 1]) * u.deg
    # Bilinear centre is mean of the four nodes: (0+4+2+10)/4=4 m.
    terrain, mask = _topographic_samples(
        [0, 1] * u.deg,
        [0, 2] * u.deg,
        [[0, 4], [2, 10]] * u.m,
        lat,
        lon,
        registration="node",
        periodic=False,
        missing=[[False, False], [False, False]],
    )
    # C00=250 cm; angular latitude does not affect a constant relief.
    order = np.array([3, 1, 0, 2])
    h_ids, h, missing = _harmonic_heights(
        Harmonics([250], [0]),
        lat[order],
        lon[order],
        unit=u.cm,
        ids=tuple(ids[i] for i in order),
        missing=[False, False, False, True],
        block_size=2,
    )
    result = _height_comparison(
        _PairedHeights(ids, lat, lon, terrain.to(u.cm), mask),
        _PairedHeights(h_ids, lat[order], lon[order], h, missing),
        **DECL,
    )
    assert result.ids == ids and result.convention == CONVENTION
    assert (
        result.terrain_source == "synthetic terrain"
        and result.harmonic_source == SOURCE
    )
    assert result.row is None and result.column is None
    assert result.residual.values.nominal.units == u.m
    assert result.terrain.mask == (False, False, False, True)
    assert result.harmonic.mask == (False, False, True, False)
    assert result.residual.mask == (False, False, True, True)
    np.testing.assert_allclose(
        result.residual.active.values.nominal.m_as(u.m), [1.5, -2.5], atol=1e-14, rtol=0
    )


def test_shared_sources_and_missing_mask():
    ids = ("a", "b")
    common = Quantity(0 * u.m, uncertainty=0.2)
    t = Quantity([1.0, 5.0] * u.m, uncertainty=[0.1, 0.2]) + common
    h = Quantity.exact([2.0, 1.0] * u.m) + common
    a = _PairedHeights(ids, [0, 20] * u.deg, [0, 10] * u.deg, t, [False, False])
    b = _PairedHeights(ids, [0, 20] * u.deg, [360, 10] * u.deg, h, [False, False])
    result = _height_comparison(a, b, **DECL)
    np.testing.assert_array_equal(result.residual.values.nominal.m_as(u.m), [-1.0, 4.0])
    np.testing.assert_allclose(
        result.residual.values.uncertainty.std.m_as(u.m), [0.1, 0.2], atol=1e-15, rtol=0
    )
    # Common calibration must cancel in the difference, not be added
    # as two independent uncertainties.
    assert result.terrain.values.uncertainty.std.m_as(u.m)[0] > 0.1
    all_missing = _height_comparison(a._replace(missing=[True, True]), b, **DECL)
    assert all_missing.residual.mask == (True, True)


@pytest.mark.parametrize("size", [1, 4, 9])
def test_bounded_blocks_and_duplicate_seam(size):
    lat = np.array([0.0, 45.0, 90.0])
    lon = np.array([0.0, 180.0, 360.0])
    phi = np.deg2rad(lat)
    psi = np.arctan2((1 - 0.2) ** 2 * np.sin(phi), np.cos(phi))
    lam = np.deg2rad(lon)
    # Independent degree-one 4pi-normalised field in geocentric angles,
    # centimetre coefficient values converted once into metres.
    h = 0.01 * (
        3
        + np.sqrt(3)
        * (4 * np.sin(psi[:, None]) + 2 * np.cos(psi[:, None]) * np.cos(lam))
    )
    h[-1, :] = h[-1, 0]  # physical equality at pole
    h[:, -1] = h[:, 0]  # duplicate seam must have matching source heights
    offset = np.array([[0.1, -0.2, 0.1], [0.0, 0.3, 0.0], [-0.1, -0.1, -0.1]])
    terrain = h + offset
    t_mask = np.array(
        [[False, False, False], [True, False, True], [False, False, False]]
    )
    h_mask = np.array(
        [[False, True, False], [False, False, False], [False, False, False]]
    )
    blocks = list(
        _rectangular_harmonic_heights(
            Harmonics([3, 4, 2], [0, 0, 0]),
            lat * u.deg,
            lon * u.deg,
            unit=u.cm,
            ellipsoid=ELL,
            missing=h_mask,
            block_size=size,
        )
    )
    inputs = []
    for block in blocks:
        values, missing = _topographic_samples(
            lat * u.deg,
            lon * u.deg,
            terrain * u.m,
            block.geodetic_latitude,
            block.longitude,
            registration="node",
            periodic=True,
            missing=t_mask,
        )
        inputs.append(
            _PairedHeights(
                block.ids, block.geodetic_latitude, block.longitude, values, missing
            )
        )
    results = list(_height_block_comparison(inputs, blocks, **DECL))
    assert max(len(r.ids) for r in results) <= size
    assert tuple(key for r in results for key in r.ids) == tuple(map(str, range(9)))
    rows = np.concatenate([r.row for r in results])
    columns = np.concatenate([r.column for r in results])
    np.testing.assert_array_equal(rows, np.repeat(np.arange(3), 3))
    np.testing.assert_array_equal(columns, np.tile(np.arange(3), 3))
    mask = np.concatenate([r.residual.mask for r in results])
    np.testing.assert_array_equal(mask, (t_mask | h_mask).ravel())
    values = np.concatenate([r.residual.values.nominal.m_as(u.m) for r in results])
    np.testing.assert_allclose(values[~mask], offset.ravel()[~mask], atol=2e-15, rtol=0)
    # The repeated first/last meridians are distinct IDs, same signed
    # physical residual, and retain their original grid columns.
    assert values[0] == pytest.approx(values[2], abs=2e-15, rel=0)
    assert [columns[0], columns[2]] == [0, 2]
    with pytest.raises(ValueError, match="Repeated"):
        list(
            _height_block_comparison(
                [inputs[0], inputs[0]], [blocks[0], blocks[0]], **DECL
            )
        )
    with pytest.raises(ValueError):
        list(_height_block_comparison(inputs, blocks[:-1], **DECL))


def test_explicit_incompatible_declarations():
    a = _PairedHeights(
        ("a", "b"), [0, 1] * u.deg, [0, 1] * u.deg, [1, 2] * u.m, [False, False]
    )
    for alternative in (
        CONVENTION._replace(
            reference=VerticalReference("ellipsoidal", "declared geoid", "zero-tide")
        ),
        CONVENTION._replace(
            reference=VerticalReference("orthometric", "declared geoid", "mean-tide")
        ),
        CONVENTION._replace(surface="ocean-surface"),
        CONVENTION._replace(latitude_kind="geocentric"),
        CONVENTION._replace(ellipsoid=Ellipsoid("other", "Moon", 3 * u.m, 0.2)),
        CONVENTION._replace(frame="other"),
        CONVENTION._replace(epoch=Epoch(2451545, scale="tt")),
    ):
        with pytest.raises(ValueError, match="convention"):
            _height_comparison(a, a, **(DECL | dict(harmonic_convention=alternative)))
    for b in (
        a._replace(ids=("a", "c")),
        a._replace(latitude=[0, 2] * u.deg),
        a._replace(longitude=[0, 2] * u.deg),
        a._replace(missing=[True, 0]),
        a._replace(height=[1, np.nan] * u.m),
    ):
        with pytest.raises(ValueError):
            _height_comparison(a, b, **DECL)
    block = next(
        _rectangular_harmonic_heights(
            Harmonics([1], [0]),
            [45] * u.deg,
            [0] * u.deg,
            unit=u.m,
            ellipsoid=ELL,
            missing=[[False]],
            block_size=1,
        )
    )
    corresponding = _PairedHeights(
        block.ids, block.geodetic_latitude, block.longitude, [1] * u.m, [False]
    )
    with pytest.raises(ValueError, match="latitude convention"):
        _height_comparison(
            corresponding, block._replace(geocentric_latitude=[45] * u.deg), **DECL
        )


def test_block_alignment_in_terrain_order():
    block = next(
        _rectangular_harmonic_heights(
            Harmonics([1], [0]),
            [0] * u.deg,
            [0, 360] * u.deg,
            unit=u.m,
            ellipsoid=ELL,
            missing=[[False, False]],
            block_size=2,
        )
    )
    terrain = _PairedHeights(
        block.ids[::-1],
        [0, 0] * u.deg,
        [0, 360] * u.deg,
        [2, 3] * u.m,
        [False, False],
    )
    result = _height_comparison(terrain, block, **DECL)
    assert result.ids == ("1", "0")
    np.testing.assert_array_equal(result.row, [0, 0])
    np.testing.assert_array_equal(result.column, [1, 0])
    np.testing.assert_array_equal(result.residual.values.nominal.m_as(u.m), [1, 2])
