import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity, Source
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing.heights import VerticalReference

from pygeoid.estimation._height_contrast_modes import _height_contrast_modes
from pygeoid.estimation._raster_modes import _raster_modes
from pygeoid.models._harmonic_heights import (
    _harmonic_heights,
    _rectangular_harmonic_heights,
)
from pygeoid.models._height_comparison import _HeightConvention, _PairedHeights

CONVENTION = _HeightConvention(
    Ellipsoid("sphere", "Earth", 2 * u.m, 0),
    VerticalReference("orthometric", "datum", "zero-tide"),
    "F",
    "geodetic",
    "signed",
)
DECL = dict(
    terrain_convention=CONVENTION,
    harmonic_convention=CONVENTION,
    terrain_source="terrain",
    harmonic_source="relief",
)


def test_dense_bilinear_response_and_exact_shared_cancellation():
    ids = ("centre", "edge", "raster gap", "harmonic gap", "quarter")
    lat = np.array([1, 0, 2, 0, 0.5]) * u.deg
    lon = np.array([1, 3, 4, 0, 0.5]) * u.deg
    z = np.array([[2, 4, 8], [6, 10, np.nan]])
    calibration = np.array([[1, 3, -1], [5, 7, np.nan]])
    raster_only = np.array([[0, 2, -2], [4, 6, np.nan]])
    common = Source("common datum", False)
    scale = Source("calibration", True)
    separate = Source("raster only", True)
    raster = _raster_modes(
        [0, 2] * u.deg,
        [0, 2, 4] * u.deg,
        z * u.m,
        lat,
        lon,
        registration="node",
        periodic=False,
        missing=np.isnan(z),
        modes={
            "datum": np.where(np.isnan(z), np.nan, 2.0) * u.m,
            "scale": calibration * u.m,
            "local": raster_only * u.m,
        },
    )
    terrain = _PairedHeights(ids, lat, lon, raster.nominal, raster.missing)
    # Independently synthesize constant angular relief and calibration
    # responses in a different order and centimetre units.
    order = np.array([3, 2, 4, 0, 1])
    h_ids = tuple(ids[i] for i in order)

    def synth(value):
        return _harmonic_heights(
            Harmonics([value], [0]),
            lat[order],
            lon[order],
            unit=u.cm,
            ids=h_ids,
            missing=[True, False, False, False, False],
            block_size=2,
        )

    _, h, missing = synth(300)
    harmonic = _PairedHeights(h_ids, lat[order], lon[order], h, missing)
    result = _height_contrast_modes(
        terrain,
        harmonic,
        terrain_modes={
            common: (ids[::-1], raster.responses["datum"][::-1]),
            scale: (ids, raster.responses["scale"]),
            separate: (ids, raster.responses["local"]),
        },
        harmonic_modes={
            common: (h_ids, synth(200)[1].to(u.cm)),
            scale: (h_ids, synth(100)[1]),
            separate: (h_ids, synth(0)[1]),
        },
        **DECL,
    )

    # Independent dense bilinear operator for the three matched active
    # samples (row-major raster node order). Weights are exact dyadics;
    # the masked last node has zero weight in every active row.
    w = np.array(
        [
            [1 / 4, 1 / 4, 0, 1 / 4, 1 / 4, 0],
            [0, 1 / 2, 1 / 2, 0, 0, 0],
            [9 / 16, 3 / 16, 0, 3 / 16, 1 / 16, 0],
        ]
    )
    active = result.residual.active
    assert result.ids == ids
    assert result.terrain.mask == (False, False, True, False, False)
    assert result.harmonic.mask == (False, False, False, True, False)
    assert result.residual.mask == (False, False, True, True, False)
    assert active.ids == ("centre", "edge", "quarter")
    expected_nominal = w @ np.nan_to_num(z).ravel() - 3
    expected = np.column_stack(
        [
            w @ np.nan_to_num(calibration).ravel() - 1,
            w @ np.nan_to_num(raster_only).ravel(),
        ]
    )
    np.testing.assert_array_equal(active.values.nominal.m_as(u.m), expected_nominal)
    for i, source in enumerate((scale, separate)):
        np.testing.assert_array_equal(
            active.values.responses[source].toarray().ravel(), expected[:, i]
        )
    # Unknown common datum cancels exactly, including its unknown
    # uncertainty, whereas non-common directions remain correlated across
    # sample positions. No round-off tolerance needed for these dyadics.
    assert active.values.uncertainty.missing == ()
    np.testing.assert_array_equal(active.values.responses[common].toarray(), 0)
    np.testing.assert_array_equal(
        active.values.covariance(active.values).m_as(u.m**2), expected @ expected.T
    )


def test_block_retains_indices_and_all_masked():
    (block,) = _rectangular_harmonic_heights(
        Harmonics([1], [0]),
        [0] * u.deg,
        [0, 1] * u.deg,
        unit=u.m,
        ellipsoid=CONVENTION.ellipsoid,
        missing=[[False, True]],
        block_size=2,
    )
    ids = block.ids[::-1]
    t = _PairedHeights(ids, [0, 0] * u.deg, [1, 0] * u.deg, [2, 3] * u.m, [True, True])
    shared = Source("datum", True)
    result = _height_contrast_modes(
        t,
        block,
        terrain_modes={shared: (ids, [np.nan, np.nan] * u.m)},
        harmonic_modes={shared: (block.ids, [1, np.nan] * u.m)},
        **DECL,
    )
    assert result.ids == ids
    assert result.residual.mask == (True, True)
    np.testing.assert_array_equal(result.row, [0, 0])
    np.testing.assert_array_equal(result.column, [1, 0])


def test_reject_implicit_support_and_incompatible_conventions():
    ids = ("a", "b")
    sample = _PairedHeights(
        ids, [0, 1] * u.deg, [0, 1] * u.deg, [1, 2] * u.m, [False, False]
    )
    source = Source("same label", False)
    other = Source("same label", False)
    good = {source: (ids, [1, 2] * u.m)}
    for wrong in (
        {other: (ids, [1, 2] * u.m)},
        {source: (("a", "c"), [1, 2] * u.m)},
        {source: (("a", "a"), [1, 2] * u.m)},
        {source: (ids, [1, np.nan] * u.m)},
        {source: (ids, [1, 2] * u.s)},
        {source: (ids, [1] * u.m)},
        {},
    ):
        with pytest.raises((TypeError, ValueError)):
            _height_contrast_modes(
                sample, sample, terrain_modes=good, harmonic_modes=wrong, **DECL
            )
    for convention in (
        CONVENTION._replace(frame="other"),
        CONVENTION._replace(
            reference=VerticalReference("orthometric", "other", "zero-tide")
        ),
    ):
        with pytest.raises(ValueError, match="convention"):
            _height_contrast_modes(
                sample,
                sample,
                terrain_modes=good,
                harmonic_modes=good,
                **(DECL | {"harmonic_convention": convention}),
            )
    with pytest.raises(ValueError, match="coordinates"):
        _height_contrast_modes(
            sample,
            sample._replace(longitude=[0, 2] * u.deg),
            terrain_modes=good,
            harmonic_modes=good,
            **DECL,
        )


def test_preserve_other_measurement_uncertainty_without_double_counting():
    ids = ("p",)
    original = Source("existing", True)
    mode = Source("new mode", True)
    a = _PairedHeights(
        ids,
        [0] * u.deg,
        [0] * u.deg,
        Quantity.from_responses([3] * u.m, {original: [[2]]}),
        [False],
    )
    b = a._replace(height=[1] * u.m)
    modes = {mode: (ids, [1] * u.m)}
    r = _height_contrast_modes(a, b, terrain_modes=modes, harmonic_modes=modes, **DECL)
    assert r.residual.values.covariance(r.residual.values).m_as(u.m**2)[0, 0] == 4
    with pytest.raises(ValueError, match="already present"):
        _height_contrast_modes(
            a,
            b,
            terrain_modes={original: (ids, [1] * u.m)},
            harmonic_modes={original: (ids, [1] * u.m)},
            **DECL,
        )
