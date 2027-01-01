from math import pi

import numpy as np
import pytest

from pygeoid.estimation._interval_covariance import _interval_covariance


def _entries():
    zero = ("declared zero", (1998, 2002, "constant", 0, 2000, None))
    base = ("monopole", (1998, 2002, "constant", 1, 2000, None))
    c = [
        ("left", (1998, 2000, "constant", 2, 2000, None)),
        ("trend", (1998, 2000, "linear", 3, 2000, None)),
        ("cycle", (1998, 2000, "cosine", 4, 2000, 4)),
        ("right", (2000, 2002, "constant", 5, 2000, None)),
        # Same trend source and origin carried across the validity boundary.
        ("trend", (2000, 2002, "linear", 3, 2000, None)),
        ("cycle", (2000, 2002, "cosine", 4, 2000, 4)),
    ]
    s = [
        ("offset", (1998, 2002, "constant", 1, 2000, None)),
        ("trend", (1998, 2002, "linear", 3, 2000, None)),
    ]
    return [([base], [zero]), (c, [zero]), ([zero], s)]


INTERVALS = {
    "crossing": (1999, 2001),
    "right": (2000, 2002),
    "left": (1998, 2000),
}
SUPPORT = ((1, "C"), (2, "S"))
SOURCES = ("left", "right", "trend", "cycle", "offset")


def _solve(entries=None, **changes):
    options = dict(
        intervals=INTERVALS,
        support=SUPPORT,
        convention="caller-resolved numerical years",
        source_ids=SOURCES,
        formal=np.eye(5),
        calibrated=None,
    )
    return _interval_covariance(
        1, _entries() if entries is None else entries, **(options | changes)
    )


def _analytic():
    # Independent integrals. Mean of t-origin over [-1,1] is zero, over
    # [0,2] is 1, over [-2,0] is -1. Integral cos(pi*t/2) over [-1,1]
    # divided by width 2 is 2/pi; over each half period its integral is zero.
    j = np.array(
        [
            [0.5, 0.5, 0, 2 / pi, 0],
            [0, 0, 0, 0, 1],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 0, 1],
            [1, 0, -1, 0, 0],
            [0, 0, -1, 0, 1],
        ]
    )
    return j, (j @ [2, 5, 3, 4, 1]).reshape(3, 2)


def test_analytic_joint_means_and_boundary_provenance():
    formal = np.diag([4.0, 9.0, 16.0, 25.0, 1.0])
    formal[0, 1] = formal[1, 0] = 1.2
    formal[2, 3] = formal[3, 2] = -0.3
    calibrated = np.diag([1.0, 4.0, 9.0, 16.0, 25.0])
    result = _solve(formal=formal, calibrated=calibrated)
    j, means = _analytic()
    assert result["support"] == SUPPORT and result["source_ids"] == SOURCES
    assert result["rows"] == tuple(
        (key, *item) for key in INTERVALS for item in SUPPORT
    )
    assert result["intervals"] == tuple(INTERVALS.items())
    assert result["convention"] == "caller-resolved numerical years"
    # Absolute tolerances allow only binary64 phase/weighted sums and small
    # factorisation error at covariance scale <100, not a physical uncertainty.
    np.testing.assert_allclose(result["response"], j, rtol=0, atol=3e-15)
    np.testing.assert_allclose(result["means"], means, rtol=0, atol=1e-14)
    for name, matrix in (("formal", formal), ("calibrated", calibrated)):
        np.testing.assert_allclose(result[name], j @ matrix @ j.T, rtol=0, atol=2e-13)
    assert result["response"][0, 2] == 0  # cancellation before propagation
    assert result["formal"][2, 4] < 0  # shared signed trend, despite separate windows
    trends = [t for t in result["terms"][("crossing", 1, "C")] if t.identity == "trend"]
    assert [t.origin for t in trends] == [2000, 2000]
    assert [t.active_window for t in trends] == [(1999, 2000), (2000, 2001)]
    assert [t.weight for t in trends] == [-0.25, 0.25]


def test_calibrated_missingness_and_source_cancellation():
    j, _ = _analytic()
    calibrated = np.diag([1.0, 4.0, 0.0, 16.0, 25.0])
    expected = j @ calibrated @ j.T
    calibrated[2, 2] = np.nan
    affected = j[:, 2] != 0
    expected[np.ix_(affected, affected)] = np.nan
    result = _solve(formal=None, calibrated=calibrated)
    assert result["formal"] is None
    np.testing.assert_array_equal(np.isnan(result["calibrated"]), np.isnan(expected))
    np.testing.assert_allclose(
        result["calibrated"], expected, atol=2e-13, rtol=0, equal_nan=True
    )
    assert np.isfinite(result["calibrated"][:2]).all()
    # Swap absent and partial covariance families: missingness is independent.
    other = _solve(formal=calibrated, calibrated=None)
    assert other["calibrated"] is None
    np.testing.assert_array_equal(np.isnan(other["formal"]), np.isnan(expected))


def test_common_support_frozen_and_invalid_inputs():
    original = _entries()
    streamed = ((iter(c), iter(s)) for c, s in original)
    result = _solve(streamed)
    np.testing.assert_allclose(result["response"], _analytic()[0], atol=3e-15, rtol=0)
    for changes in (
        {"intervals": {"only": (1999, 2001)}},
        {"intervals": {"ok": (1999, 2001), "gap": (2001, 2003)}},
        {"intervals": {"ok": (1999, 2001), "reverse": (2000, 1999)}},
        {"support": ((True, "C"),)},
        {"support": ((3, "C"),)},
        {"support": ((1, "C"), (1, "C"))},
        {"support": {(1, "C")}},
        {"convention": " "},
        {"source_ids": SOURCES[:-1], "formal": np.eye(4)},
        {"formal": np.diag([1.0, 1.0, -1.0, 1.0, 1.0])},
    ):
        with pytest.raises(ValueError):
            _solve(**changes)
    with pytest.raises(ValueError, match="packed"):
        _solve(original[:-1])


def test_shared_parameter_cannot_mix_linear_rates_and_amplitudes():
    entries = _entries()
    entries[1][0][1] = ("left", (1998, 2000, "linear", 3, 2000, None))
    with pytest.raises(ValueError, match="units"):
        _solve(entries)
