"""Direct resampling controls at moving, periodic and masked sites."""

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._track_responses import _track_responses
from pygeoid.models._monthly_points import _monthly_points


@pytest.fixture
def inputs():
    ids = ("moving", "seam", "corner")
    latitudes = [0, 2] * u.deg
    longitudes = [0, 180, 360] * u.deg
    z = np.array([[0.0, 10.0, 0.0], [4.0, 14.0, 4.0]])
    hole = np.array([[False, False, False], [False, True, False]])
    local_hole = np.array([[False, True, False], [False, False, False]])
    clear = np.zeros_like(hole)
    rows = [("Jan", z * u.m, hole), ("Feb", None, None), ("Mar", (z + 1) * u.m, hole)]
    tracks = {
        "Jan": (ids, [0, 0, 2] * u.deg, [45, -90, 0] * u.deg),
        "Feb": None,
        "Mar": (ids, [0, 1, 1] * u.deg, [135, 450, 360] * u.deg),
    }
    shared = np.array([[-2.0, 6.0, -2.0], [2.0, 10.0, 2.0]])
    local = np.array([[-100.0, -300.0, -100.0], [-500.0, -700.0, -500.0]])
    # Deliberately supply mapping order different from explicit source_names.
    fields = {
        "zero": (np.zeros_like(z) * u.m, clear),
        "local": (local * u.cm, local_hole),
        "shared": (shared * u.m, clear),
    }
    modes = {"Jan": fields, "Mar": fields.copy()}
    kw = dict(
        latitudes=latitudes,
        longitudes=longitudes,
        tracks=tracks,
        ids=ids,
        registration="node",
        periodic=True,
        unit=u.cm,
        source_names=("shared", "local", "zero"),
        modes=modes,
    )
    return rows, kw


def test_moving_tracks_wrapping_and_missing_corners(inputs):
    rows, kw = inputs
    jan, gap, mar = list(_track_responses(rows, **kw))
    assert (jan.month, gap.month, mar.month) == ("Jan", "Feb", "Mar")
    assert jan.ids == gap.ids == mar.ids == kw["ids"]
    assert jan.sources == gap.sources == mar.sources == kw["source_names"]
    assert gap.values is gap.responses is gap.missing is gap.response_missing is None
    assert gap.latitude is gap.longitude is None
    assert jan.values.units == jan.responses.units == u.cm
    # Independent bilinear nodal results in cm. First row of shared map
    # at unwrapped 45 and 135 degrees: -2+8/4=0, -2+3*8/4=4 m.
    # -90 wraps to 270, 450 to 90, 360 to 0. The lower-row 180°
    # node is missing but has zero weight at an exact upper-row node.
    np.testing.assert_array_equal(jan.values.m_as(u.cm), [250, 500, 400])
    np.testing.assert_allclose(
        mar.values.m_as(u.cm), [850, np.nan, 300], rtol=0, atol=0, equal_nan=True
    )
    np.testing.assert_array_equal(jan.missing, [False, False, False])
    np.testing.assert_array_equal(mar.missing, [False, True, False])
    np.testing.assert_array_equal(
        jan.responses.m_as(u.cm), [[0, np.nan, 0], [200, np.nan, 0], [200, -500, 0]]
    )
    np.testing.assert_array_equal(
        mar.responses.m_as(u.cm),
        [[400, np.nan, 0], [np.nan, np.nan, np.nan], [0, -300, 0]],
    )
    np.testing.assert_array_equal(
        jan.response_missing,
        [[False, True, False], [False, True, False], [False, False, False]],
    )
    np.testing.assert_array_equal(
        mar.response_missing,
        [[False, True, False], [True, True, True], [False, False, False]],
    )
    # Requested longitude retained, not silently replaced by wrapped label.
    np.testing.assert_array_equal(jan.longitude.m_as(u.deg), [45, -90, 0])
    np.testing.assert_array_equal(mar.longitude.m_as(u.deg), [135, 450, 360])
    # Independent direct resampling of the perturbed map at that month's
    # actual coordinates and combined mask. Binary-exact 1/8 perturbation
    # and small map values; allow 2e-12 cm roundoff on the signed difference.
    step = 0.125
    for result, (month, values, missing) in zip((jan, gap, mar), rows, strict=True):
        if values is None:
            continue
        ids, lat, lon = kw["tracks"][month]
        for i, name in enumerate(kw["source_names"]):
            perturbation, extra_mask = kw["modes"][month][name]
            mask = missing | extra_mask
            two = list(
                _monthly_points(
                    [
                        (month, values + step * perturbation, mask),
                        ("other", values - step * perturbation, mask),
                    ],
                    latitudes=kw["latitudes"],
                    longitudes=kw["longitudes"],
                    latitude=lat,
                    longitude=lon,
                    ids=ids,
                    registration="node",
                    periodic=True,
                    unit=u.cm,
                )
            )
            _, _, plus, plus_mask = two[0]
            _, _, minus, minus_mask = two[1]
            np.testing.assert_array_equal(
                result.response_missing[:, i], plus_mask | minus_mask
            )
            expected = (plus - minus) / (2 * step)
            np.testing.assert_allclose(
                result.responses[:, i].m_as(u.cm),
                expected.m_as(u.cm),
                atol=2e-12,
                rtol=0,
                equal_nan=True,
            )


def test_reverse_grid_order_and_gap_with_position(inputs):
    rows, kw = inputs
    baseline = list(_track_responses(rows, **kw))
    reversed_rows = [
        (month, None, None)
        if values is None
        else (month, values[::-1, ::-1], missing[::-1, ::-1])
        for month, values, missing in rows
    ]
    reversed_modes = {
        month: {
            name: (v[::-1, ::-1], mask[::-1, ::-1])
            for name, (v, mask) in fields.items()
        }
        for month, fields in kw["modes"].items()
    }
    track = kw["tracks"] | {"Feb": (kw["ids"], [1, 1, 1] * u.deg, [0, 270, 45] * u.deg)}
    revised = list(
        _track_responses(
            reversed_rows,
            **(
                kw
                | dict(
                    latitudes=kw["latitudes"][::-1],
                    longitudes=kw["longitudes"][::-1],
                    tracks=track,
                    modes=reversed_modes,
                )
            ),
        )
    )
    for a, b in zip(baseline, revised, strict=True):
        if a.values is not None:
            np.testing.assert_array_equal(a.values.magnitude, b.values.magnitude)
            np.testing.assert_array_equal(a.responses.magnitude, b.responses.magnitude)
            np.testing.assert_array_equal(a.response_missing, b.response_missing)
    assert revised[1].responses is None
    np.testing.assert_array_equal(revised[1].latitude.m_as(u.deg), [1, 1, 1])


def test_invalid_track_mode_support_and_seam(inputs):
    rows, kw = inputs
    track = kw["tracks"]
    modes = kw["modes"]
    bad_track = track | {"Jan": (kw["ids"][::-1], track["Jan"][1], track["Jan"][2])}
    missing_mode = modes | {"Jan": {"shared": modes["Jan"]["shared"]}}
    extra_gap = modes | {"Feb": modes["Jan"]}
    bad = modes["Jan"]["shared"][0].magnitude.copy()
    bad[0, -1] += 1
    bad_seam = modes | {
        "Jan": modes["Jan"] | {"shared": (bad * u.m, modes["Jan"]["shared"][1])}
    }
    unknown = modes | {
        "Jan": modes["Jan"] | {"shared": (None, modes["Jan"]["shared"][1])}
    }
    for change in (
        {"tracks": bad_track},
        {"modes": missing_mode},
        {"modes": extra_gap},
        {"modes": bad_seam},
        {"modes": unknown},
        {"source_names": ("shared", "shared")},
        {"source_names": "abc"},
        {"unit": u.s},
        {"tracks": track | {"extra": None}},
    ):
        with pytest.raises((ValueError, TypeError)):
            list(_track_responses(rows, **(kw | change)))
    with pytest.raises(ValueError, match="Duplicate"):
        list(_track_responses(rows + [rows[0]], **kw))
