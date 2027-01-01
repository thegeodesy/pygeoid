from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.models._geoid_samples import _geoid_samples
from pygeoid.models._geoid_terrain import _GeoidTerrainGrid, _restore_geoid_terrain

IDS = tuple("abcdef")
MASK = [False] * 6
SURFACE = Ellipsoid("Synthetic", "Earth", 6371 * u.km, 0)
GEOID = VerticalReference("orthometric", "declared geoid", "zero-tide")
TARGET = VerticalReference("ellipsoidal", "declared ellipsoid", "zero-tide")
EPOCH = Epoch(2451545, scale="tt")


def _grid(column, *, stage="uncorrected", source="model", **kw):
    metadata = (
        dict(
            latitude=[-1, 1] * u.deg,
            longitude=[10, 20, 30] * u.deg,
            ellipsoid=SURFACE,
            frame="F",
            epoch=EPOCH,
            geoid_reference=GEOID,
            ellipsoidal_reference=TARGET,
            stage=stage,
            source=source,
        )
        | kw
    )
    return _GeoidTerrainGrid.from_samples(column, **metadata)


def test_restore_masked_two_by_three_existing_geoid_samples():
    # A first approximation from the existing helper, with explicit
    # independent terrain heights relative to the same geoid.
    base = np.array([1.0, 2.0, -1.0, 0.0, 4.0, 5.0])
    terrain = np.array([0.0, 100.0, -50.0, 300.0, 0.0, 1000.0])
    gamma = np.full(6, 10.0)
    g = 6.6743e-11
    rho = 2670.0
    base_mask = [False, True, False, False, False, False]
    terrain_mask = [False, False, False, False, True, False]
    p = u.m**2 / u.s**2
    columns = (
        (IDS, base * gamma * p, base_mask),
        (IDS, base * gamma * p, MASK),
        (IDS, gamma * u.m / u.s**2, MASK),
        (IDS, terrain * u.m, MASK),
    )
    labels, first_mask, (first, _, n70, _) = _geoid_samples(
        IDS, columns, density=rho * u.kg / u.m**3, G=g * u.m**3 / u.kg / u.s**2
    )
    model = _grid((labels, first, first_mask))
    # Independent signed terrain H, correction magnitude positive for
    # either sign of H. Reverse source rows and columns with their IDs.
    c = 2 * np.pi * g * rho * terrain**2 / gamma
    source_values = c.copy()
    source_values[4] = np.nan
    correction = _grid(
        (IDS[::-1], source_values[::-1] * 100 * u.cm, terrain_mask[::-1]),
        stage="terrain-correction",
        source="terrain",
        latitude=[1, -1] * u.deg,
        longitude=[30, 20, 10] * u.deg,
    )
    r = _restore_geoid_terrain(model, correction, convention="subtract-topographic")
    assert r.uncorrected is model and r.correction is correction
    assert r.restored.stage == "restored"
    assert r.restored.source == "model" and r.restored.correction_source == "terrain"
    assert r.restored.shape == (2, 3)
    assert r.restored.samples.ids == r.aligned_correction.ids == IDS
    assert r.aligned_correction.mask == tuple(terrain_mask)
    assert r.restored.samples.mask == (False, True, False, False, True, False)
    valid = np.array([0, 2, 3, 5])
    got = r.restored.samples.values.nominal.m_as(u.m)
    np.testing.assert_allclose(got[valid], (base - c)[valid], atol=2e-15, rtol=0)
    np.testing.assert_allclose(got[valid], n70.m_as(u.m)[valid], atol=2e-15, rtol=0)
    np.testing.assert_array_equal(got[[1, 4]], [0, 0])
    assert r.restored.samples.active.ids == ("a", "c", "d", "f")
    assert np.isnan(first.magnitude[1])  # original sample not changed
    assert model.samples.values.nominal.m_as(u.m)[4] == 4
    assert set(r.restored.samples.values.uncertainty.missing) == {"model", "terrain"}
    with pytest.raises(ValueError, match="uncorrected"):
        _restore_geoid_terrain(
            r.restored, correction, convention="subtract-topographic"
        )


def test_shared_and_independent_uncertainty_and_explicit_sign():
    observations = Quantity(np.arange(1.0, 7.0) * u.m, uncertainty=0.1)
    base = _grid((IDS, observations, MASK))
    # Same source, opposite signed sensitivity, reordered node identities.
    shared = _grid(
        (IDS[::-1], -observations[::-1], MASK),
        stage="terrain-correction",
        source="terrain",
        latitude=[1, -1] * u.deg,
        longitude=[30, 20, 10] * u.deg,
    )
    r = _restore_geoid_terrain(base, shared, convention="signed-addition")
    np.testing.assert_array_equal(
        r.restored.samples.values.nominal.m_as(u.m), np.zeros(6)
    )
    np.testing.assert_array_equal(
        r.restored.samples.values.uncertainty.std.m_as(u.m), np.zeros(6)
    )
    with pytest.raises(ValueError, match="nonnegative"):
        _restore_geoid_terrain(base, shared, convention="subtract-topographic")

    independent = _grid(
        (IDS, Quantity(np.ones(6) * u.m, uncertainty=0.2), MASK),
        stage="terrain-correction",
        source="independent",
    )
    r = _restore_geoid_terrain(base, independent, convention="subtract-topographic")
    np.testing.assert_array_equal(
        r.restored.samples.values.nominal.m_as(u.m), np.arange(6)
    )
    np.testing.assert_allclose(
        r.restored.samples.values.uncertainty.std.m_as(u.m),
        np.full(6, np.sqrt(0.1**2 + 0.2**2)),
        atol=2e-15,
        rtol=0,
    )


def test_refuse_missing_or_nonmatching_grid():
    base = _grid((IDS, np.ones(6) * u.m, MASK))
    correction = _grid(
        (IDS, np.zeros(6) * u.m, MASK), stage="terrain-correction", source="terrain"
    )
    invalid = (
        None,
        replace(correction, longitude=[10, 20, 31] * u.deg),
        replace(correction, latitude=[-1, 0, 1] * u.deg, longitude=[10, 20] * u.deg),
        replace(correction, frame="G"),
        replace(correction, epoch=Epoch(2451546, scale="tt")),
        replace(
            correction,
            geoid_reference=VerticalReference(
                "orthometric", "wrong geoid", "zero-tide"
            ),
        ),
        replace(
            correction,
            ellipsoidal_reference=VerticalReference(
                "ellipsoidal", "wrong ellipsoid", "zero-tide"
            ),
        ),
        _grid(
            (IDS[:-1] + ("other",), np.zeros(6) * u.m, MASK),
            stage="terrain-correction",
            source="terrain",
        ),
        _grid(
            (IDS[::-1], np.zeros(6) * u.m, MASK),
            stage="terrain-correction",
            source="terrain",
        ),  # IDs wrong coordinates
    )
    for grid in invalid:
        with pytest.raises(ValueError):
            _restore_geoid_terrain(base, grid, convention="subtract-topographic")
    with pytest.raises(ValueError, match="convention"):
        _restore_geoid_terrain(base, correction, convention=None)
    with pytest.raises(ValueError):
        _grid(
            (IDS, np.ones(6) * u.m, MASK),
            geoid_reference=VerticalReference("orthometric", "unknown tide", None),
        )
    with pytest.raises(ValueError):
        _grid(
            (IDS, np.ones(6) * u.m, MASK),
            geoid_reference=VerticalReference("orthometric", "wrong tide", "tide-free"),
        )
    with pytest.raises(ValueError):
        _grid((IDS[:-1], np.ones(5) * u.m, MASK[:-1]))
    with pytest.raises(ValueError):
        _grid((IDS, np.ones(6) * u.m, MASK[:-1]))
    with pytest.raises((TypeError, ValueError)):
        _grid((IDS, np.ones(6) * u.m, [np.ma.array(False, mask=True), *MASK[1:]]))
    with pytest.raises(ValueError):
        _grid((IDS, np.full(6, np.nan) * u.m, MASK))
    with pytest.raises(ValueError):
        _grid(
            (IDS, np.ones(6) * u.m, MASK),
            latitude=np.array([np.iinfo(np.int64).min, 0]) * u.deg,
        )


def test_complete_mask_preserved_not_filled():
    base = _grid((IDS, np.ones(6) * u.m, MASK))
    correction = _grid(
        (IDS, np.full(6, np.nan) * u.m, [True] * 6),
        stage="terrain-correction",
        source="terrain",
    )
    r = _restore_geoid_terrain(base, correction, convention="signed-addition")
    assert all(r.restored.samples.mask)
    with pytest.raises(ValueError, match="masked"):
        r.restored.samples.active
