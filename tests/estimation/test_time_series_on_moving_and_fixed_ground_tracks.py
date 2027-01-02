"""Independent interpolation and covariance checks on labelled tracks."""

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._track_contrasts import _track_contrasts


@pytest.fixture
def inputs():
    # Nodal longitude seam, fixed IDs deliberately share the same position.
    nominal = np.array([[1.0, 9.0, 1.0], [5.0, 13.0, 5.0]])
    clear = np.zeros_like(nominal, dtype=bool)
    hole = clear.copy()
    hole[1, 1] = True
    shared = np.array([[2.0, 6.0, 2.0], [4.0, 8.0, 4.0]])
    local = np.array([[1.0, -3.0, 1.0], [5.0, 1.0, 5.0]])
    common = np.full_like(nominal, 100.0)
    rows = [
        ("a", nominal * u.m, clear),
        ("gap", None, None),
        ("b", nominal * u.m, clear),
        ("c", nominal * u.m, hole),
    ]
    fixed = (("f1", "f2"), [0, 0] * u.deg, [0, 360] * u.deg)
    m = ("m1", "m2")
    tracks = {
        "a": (m, [0, 0] * u.deg, [0, -90] * u.deg),
        "gap": None,
        "b": (m, [1, 0] * u.deg, [450, 180] * u.deg),
        "c": (m, [1, 0] * u.deg, [90, 90] * u.deg),
    }
    # Missing mode at a corner that affects the second c contrast.
    mode_hole = clear.copy()
    mode_hole[0, 1] = True
    fields = {
        "common": (common * u.m, clear),
        "shared": (shared * u.m, clear),
        "local": (local * u.m, clear),
    }
    modes = {
        "a": fields,
        "b": fields,
        "c": fields | {"local": (local * u.m, mode_hole)},
    }
    kw = dict(
        latitudes=[0, 2] * u.deg,
        longitudes=[0, 180, 360] * u.deg,
        fixed=fixed,
        moving_ids=m,
        tracks=tracks,
        registration="node",
        periodic=True,
        unit=u.cm,
        source_names=("shared", "local", "common"),
        modes=modes,
        source_covariance=[[2, 0.5, 0], [0.5, 3, 0], [0, 0, 1]],
    )
    return rows, kw


def test_direct_weighted_covariance_and_shared_point(inputs):
    rows, kw = inputs
    result = _track_contrasts(rows, **kw)
    assert result.pairs == (("f1", "m1"), ("f2", "m2"))
    assert result.sources == kw["source_names"]
    assert [x.month for x in result.samples] == ["a", "gap", "b", "c"]
    assert result.samples[0].ids == ("f1", "f2", "m1", "m2")
    np.testing.assert_array_equal(
        result.samples[2].longitude.m_as(u.deg), [0, 360, 450, 180]
    )
    # Hand-calculated bilinear differences using explicit nodal weights.
    # At a: m1 shares the fixed node; m2 is halfway between 180 and 360.
    # At b: m1 interpolates all four corners equally; m2 is the 180 node.
    # c: m1 missing nominal corner, m2 nominal valid but mode unavailable.
    expected = np.array([[0, 4], [np.nan, np.nan], [6, 8], [np.nan, 4]])
    np.testing.assert_allclose(result.values.m_as(u.m), expected, atol=0, rtol=0)
    np.testing.assert_array_equal(result.missing, np.isnan(expected))
    # Direct coefficients in SI, source columns in declared order.
    weights = np.array(
        [[0, 0, 0, 0], [-0.5, 0.5, 0, 0], [-0.75, 0.25, 0.25, 0.25], [-1, 1, 0, 0]]
    )
    nodal = np.array([[2, 1, 100], [6, -3, 100], [4, 5, 100], [8, 1, 100]])
    direct = weights @ nodal
    keep = [0, 1, 4, 5]
    got = result.responses.m_as(u.m).reshape(-1, 3)
    np.testing.assert_array_equal(got[keep], direct)
    np.testing.assert_array_equal(got[0], [0, 0, 0])
    np.testing.assert_array_equal(result.response_missing[3, 1], [False, True, False])
    assert np.isnan(got[7, 1])
    # Independent direct matrix multiplication with correlated source inputs.
    expected_cov = direct @ np.asarray(kw["source_covariance"]) @ direct.T
    cov = result.covariance.m_as(u.m**2)
    np.testing.assert_allclose(
        cov[np.ix_(keep, keep)], expected_cov, rtol=0, atol=2e-13
    )
    assert np.array_equal(cov[0, keep], np.zeros(4))
    assert np.isnan(cov[[2, 3, 6, 7]]).all()
    assert np.isnan(cov[:, [2, 3, 6, 7]]).all()
    assert result.samples[1].values is None


def test_invalid_declarations_and_masks(inputs):
    rows, kw = inputs
    for bad in (
        {"moving_ids": ("f1", "m2")},
        {
            "tracks": kw["tracks"]
            | {"a": (("m2", "m1"), [0, 0] * u.deg, [0, 0] * u.deg)}
        },
        {"tracks": kw["tracks"] | {"extra": None}},
        {"source_covariance": [[1, 2, 0], [2, 1, 0], [0, 0, 1]]},
        {"source_covariance": np.ma.array(np.eye(3), mask=False)},
        {"modes": kw["modes"] | {"gap": kw["modes"]["a"]}},
    ):
        with pytest.raises((ValueError, TypeError)):
            _track_contrasts(rows, **(kw | bad))


def test_only_gap(inputs):
    rows, kw = inputs
    result = _track_contrasts(
        [rows[1]], **(kw | {"tracks": {"gap": None}, "modes": {}})
    )
    assert result.missing.all()
    assert result.response_missing.all()
    assert np.isnan(result.covariance.magnitude).all()
