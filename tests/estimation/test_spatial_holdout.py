"""Synthetic grouped holdout controls; no geographic accuracy inference."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from pygeoid.estimation._benchmark_pairs import _benchmark_pairs
from pygeoid.estimation._height_eligibility import _height_eligibility
from pygeoid.estimation._two_mode import _check_holdout
from pygeoid.models import GravityObservations, GravityRow


def block(key, station, parent, latitude):
    position = Position.from_spherical(
        latitude * u.deg,
        0 * u.deg,
        10 * u.m,
        ellipsoid=Ellipsoid("synthetic", "Earth", 10 * u.m, 0),
        frame="F",
        epoch=Epoch(2451545, scale="tt"),
    )
    sites = FieldSites({"site": Site(station, position)})
    return GravityObservations(
        sites,
        ObservationVector([key], Quantity([0] * u.uGal)),
        {key: GravityRow("absolute", ("site",), (1,), (parent,))},
        "zero-tide",
        "residual",
        observable="inward-radial-gravity",
    )


def test_observation_ancestry_and_site_holdout():
    training = block("train", "A", "occupation", 0)
    _check_holdout(training, block("test", "B", "independent", 20))
    # Reusing an occupation ID at a different station is leakage.
    with pytest.raises(ValueError, match="observation or parent"):
        _check_holdout(training, block("test", "B", "occupation", 20))
    # A new observation ID and position cannot hide the same station ID.
    with pytest.raises(ValueError, match="physical site"):
        _check_holdout(training, block("test", "A", "independent", 20))
    # A new label cannot hide the identical Cartesian site.
    with pytest.raises(ValueError, match="Coincident"):
        _check_holdout(training, block("test", "C", "independent", 0))


def test_grouped_benchmark_eligibility():
    rows = [
        ("a", "A", (), "held", True, True, True),
        ("b", "B", (), "train", True, True, True),
        ("c", "C", ("inherited",), "held", True, True, True),
        ("d", "D", (), "held", True, None, None),
        ("e", "A", (), "held", True, True, True),
        ("f", "training-site", (), "held", True, True, True),
    ]
    kw = dict(
        training=["inherited", "training-site"],
        withheld_strata=["held"],
        training_complete=True,
    )
    expected = [True, False, False, False, True, False]
    mask, reasons = _height_eligibility(rows, **kw)
    np.testing.assert_array_equal(mask, expected)
    assert reasons == (
        (),
        ("stratum not withheld",),
        ("training overlap",),
        ("datum unknown", "coverage unknown"),
        (),
        ("training overlap",),
    )
    mask, reasons = _height_eligibility(rows, **(kw | {"training_complete": None}))
    assert not mask.any()
    assert all("unknown training provenance" in reason for reason in reasons)
    # Observation identity global, not local to a station.
    with pytest.raises(ValueError, match="duplicate observation"):
        _height_eligibility([rows[0], ("a", "B", *rows[0][2:])], **kw)

    ids = tuple(row[0] for row in rows)
    metadata = ("F", "synthetic epoch", "zero-tide", "geoid", "datum-A")
    left = (ids, [0] * 6 * u.m, [True] * 6, metadata)
    right = (ids[::-1], [1, 3, 1, 1, 1, 1] * u.m, [True] * 6, metadata)
    options = dict(
        rows=rows,
        kind="orthometric-geoid",
        groups=[row[3] for row in rows],
        valid=[True] * 6,
        conventions=metadata,
        **kw,
    )
    result = _benchmark_pairs([3] * 6 * u.m, [1] * 6 * u.m, left, right, **options)
    np.testing.assert_array_equal(result[1], expected)
    # Left residuals +2,+2 m; right +1,-1 m, even though observation
    # order was reversed. Withheld-region pooled count is 2, not 6.
    a, b = result[-1]
    np.testing.assert_array_equal(a[0].m_as(u.m)[[0, 4]], [2, 2])
    np.testing.assert_array_equal(b[0].m_as(u.m)[[0, 4]], [1, -1])
    assert a[2]["count"] == b[2]["count"] == 2
    assert b[2]["mean"].m_as(u.m) == 0
    assert b[2]["raw_rms"].m_as(u.m) == 1
    assert b[1]["train"]["count"] == 0
    with pytest.raises(ValueError, match="convention"):
        _benchmark_pairs(
            [3] * 6 * u.m,
            [1] * 6 * u.m,
            left,
            (*right[:3], (*metadata[:4], "datum-B")),
            **options,
        )
