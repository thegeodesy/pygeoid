from math import asin, cos, pi, sin, sqrt

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import WGS84
from thegeodesy.referencing import Epoch

from pygeoid.estimation import _geographic_holdout as geographic

_EPOCH = Epoch(2451545, scale="tt")
_SPHERE = Ellipsoid("test", "Earth", 1000 * u.m, 0)


def _sites(records, *, surface=_SPHERE, frame="F", epoch=_EPOCH):
    return FieldSites(
        {
            key: Site(
                station,
                Position.from_geodetic(
                    lat * u.deg,
                    lon * u.deg,
                    height * u.m,
                    ellipsoid=surface,
                    frame=frame,
                    epoch=epoch,
                ),
            )
            for key, station, lat, lon, height in records
        }
    )


def _rows(records):
    return [
        (key, station, (), "held", True, True, True) for key, station, *_ in records
    ]


def _evaluate(rows, training_sites, held_out_sites, **kwargs):
    return geographic._geographic_holdout(
        rows,
        training_sites,
        held_out_sites,
        **(
            dict(
                training=(),
                withheld_strata=("held",),
                training_complete=True,
                minimum_distance=100 * u.m,
            )
            | kwargs
        ),
    )


def test_sphere_threshold_seam_pole_and_separate_overlap(monkeypatch):
    train = [
        ("train-seam", "A", 0, 179.9, 0),
        ("train-pole", "P", 90, 0, 0),
        ("train-other", "B", 0, 30, 0),
    ]
    inside = np.rad2deg((100 - 0.0001) / 1000)
    outside = np.rad2deg((100 + 0.0001) / 1000)
    candidates = [
        ("seam", "C", 0, -179.9, 0),
        ("inside", "D", 0, 179.9 - inside, 0),
        ("outside", "E", 0, 179.9 - outside, 0),
        ("alias", "F", 0, 179.9, 0),
        ("pole", "Q", 90, 135, 10),
        ("near-pole", "R", 89.99, -180, 0),
        ("known", "A", 0, 90, 0),
        ("both", "B", 0, 30, 0),
        ("ancestor", "G", 0, 90, 0),
    ]
    rows = _rows(candidates)
    rows[-1] = (*rows[-1][:2], ("old",), *rows[-1][3:])
    t = _sites(train)
    h = _sites(candidates[::-1])  # Geometry order differs from row order.
    n_calls = []
    geodesic = geographic.inverse_geodesic

    def check_block(lat1, lon1, lat2, lon2, **kw):
        n_calls.append((len(lat1), len(lat2)))
        assert len(lat1) <= 2 and len(lat2) <= 2
        return geodesic(lat1, lon1, lat2, lon2, **kw)

    with monkeypatch.context() as p:
        p.setattr(geographic, "inverse_geodesic", check_block)
        result = _evaluate(rows, t, h, training=("old",), block_size=2)
    assert len(n_calls) == 5 * 2
    assert result.ids == tuple(row[0] for row in rows)
    np.testing.assert_array_equal(
        result.eligible, [False, False, True, False, False, False, False, False, False]
    )
    distance_reason = "insufficient geographic separation"
    assert result.reasons == (
        (distance_reason,),
        (distance_reason,),
        (),
        (distance_reason,),
        (distance_reason,),
        (distance_reason,),
        ("training overlap",),
        ("training overlap", distance_reason),
        ("training overlap",),
    )
    # Independent spherical great-circle lengths (equator, meridian,
    # and a pole). Rounding budget 5e-10 m includes conversion and geodesic.
    expected = [
        1000 * pi / 900,
        99.9999,
        100.0001,
        0,
        0,
        1000 * pi / 18000,
        1000 * pi / 3,
        0,
        1000 * pi / 3,
    ]
    np.testing.assert_allclose(
        result.nearest_distance.m_as(u.m), expected, rtol=0, atol=5e-10
    )
    assert result.nearest_training_ids == (
        "train-seam",
        "train-seam",
        "train-seam",
        "train-seam",
        "train-pole",
        "train-pole",
        "train-other",
        "train-other",
        "train-other",
    )
    for size in (1, 99):
        other = _evaluate(rows, t, h, training=("old",), block_size=size)
        np.testing.assert_array_equal(other.eligible, result.eligible)
        np.testing.assert_array_equal(
            other.nearest_distance.magnitude, result.nearest_distance.magnitude
        )
        assert other.reasons == result.reasons
        assert other.nearest_training_ids == result.nearest_training_ids


def test_ellipsoid_seam_and_independent_non_equatorial_sphere():
    a = 6378137.0
    t = _sites([("a", "A", 0, 179, 0)], surface=WGS84.surface)
    rec = [("b", "B", 0, -179, 30)]
    h = _sites(rec, surface=WGS84.surface)
    expected = a * pi / 90
    result = _evaluate(_rows(rec), t, h, minimum_distance=expected * u.m - 0.001 * u.m)
    assert result.eligible[0]
    assert abs(result.nearest_distance.m_as(u.m)[0] - expected) <= 1e-8
    r = _evaluate(_rows(rec), t, h, minimum_distance=(expected + 0.001) * u.m)
    assert not r.eligible[0]

    # Independent haversine, non-equatorial and not a symmetry axis.
    lat1, lon1, lat2, lon2 = np.deg2rad([21, 30, -38, 71])
    hav = (
        sin((lat2 - lat1) / 2) ** 2
        + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    )
    expected = 2000 * asin(sqrt(hav))
    t = _sites([("a", "A", 21, 30, 0)])
    rec = [("b", "B", -38, 71, 10)]
    result = _evaluate(_rows(rec), t, _sites(rec))
    assert abs(result.nearest_distance.m_as(u.m)[0] - expected) <= 5e-10


def test_exact_tie_and_incomplete_provenance():
    t = _sites([("a", "A", 0, 0, 0), ("b", "B", 0, 0, 0)])
    rec = [("c", "C", 0, 90, 0)]
    h = _sites(rec)
    answer = _evaluate(
        _rows(rec), t, h, minimum_distance=(1000 * pi / 2) * u.m, block_size=1
    )
    assert answer.eligible[0]
    assert answer.nearest_training_ids == ("a",)
    uncertain = _evaluate(_rows(rec), t, h, training_complete=None)
    assert not uncertain.eligible[0]
    assert uncertain.reasons == (("unknown training provenance",),)


@pytest.mark.parametrize(
    "opts",
    [
        {"minimum_distance": 100},
        {"minimum_distance": 0 * u.m},
        {"minimum_distance": np.inf * u.m},
        {"minimum_distance": [1, 2] * u.m},
        {"block_size": 0},
        {"block_size": True},
    ],
)
def test_invalid_threshold_and_block(opts):
    rec = [("c", "C", 0, 90, 0)]
    t = _sites([("a", "A", 0, 0, 0)])
    with pytest.raises((TypeError, ValueError)):
        _evaluate(_rows(rec), t, _sites(rec), **opts)


def test_geometry_identity_surface_frame_and_epoch_mismatch():
    t = _sites([("a", "A", 0, 0, 0)])
    rec = [("b", "B", 0, 90, 0)]
    rows = _rows(rec)
    for geometry in (
        _sites(rec, surface=WGS84.surface),
        _sites(rec, frame="another"),
        _sites(rec, epoch=Epoch(2451546, scale="tt")),
        _sites([("different", "B", 0, 90, 0)]),
        _sites([("b", "different", 0, 90, 0)]),
    ):
        with pytest.raises(ValueError):
            _evaluate(rows, t, geometry)


@pytest.mark.parametrize("ancestor", [" source", "source ", "unspecified"])
def test_ambiguous_ancestry_cannot_bypass_overlap_at_long_range(ancestor):
    train = _sites([("t", "A", 0, 0, 0)])
    held = _sites([("h", "B", 0, 90, 0)])
    rows = [("h", "B", (ancestor,), "held", True, True, True)]
    with pytest.raises(ValueError, match="identity"):
        _evaluate(rows, train, held, training=("source",))
