from dataclasses import replace
from math import cos, pi, sin

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch, Interval

from pygeoid.models import GravityModel, ModelSource
from pygeoid.models._interval_coefficients import _interval_coefficients
from pygeoid.models._model_pair import _ComparisonSpecification
from pygeoid.models._monthly_residuals import _monthly_residuals

GM = u.m**3 / u.s**2
DAY = 86400_000_000_000
ORIGIN = Epoch(2451545, scale="tt")
SURFACE = Ellipsoid("S", "Earth", 3 * u.m, 0)


def day(n):
    return ORIGIN + Interval(n * DAY)


def spec(**opts):
    return _ComparisonSpecification(
        **(
            dict(
                gm=4 * GM,
                radius=2 * u.m,
                body="Earth",
                frame="F",
                tide_system="zero-tide",
                normalisation="4pi",
                min_degree=1,
                max_degree=1,
                ellipsoid=SURFACE,
                complete=(True, True),
            )
            | opts
        )
    )


def model(name, h, *, gm, radius, errors=None):
    return GravityModel(
        name=name,
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        coefficients=h,
        gm=gm * GM,
        radius=radius * u.m,
        errors={} if errors is None else errors,
        source=ModelSource(
            name, {"monthly": "b", "analytic": "a", "midpoint": "c"}[name] * 64
        ),
    )


def case():
    # Actual irregular coverage days 15..45 relative to an explicit
    # synthetic 360-day year. The monthly effective day is 25, not
    # midpoint day 30 and not inferred from its arbitrary label.
    start, end = 15 / 360, 45 / 360
    t = (start + end) / 2
    p = 2 * pi
    cmean = 0.1 + 0.02 * (sin(p * end) - sin(p * start)) / (p * (end - start))
    smean = -0.03 * (cos(p * start) - cos(p * end)) / (p * (end - start))
    cpoint = 0.1 + 0.02 * cos(p * t)
    spoint = -0.03 * sin(p * t)
    # Use the existing analytic interval assembler, not a midpoint
    # substitute. Native GM=2 and radius=6 give degree-1 scale factor
    # (2/4)*(6/2)=1.5 into the explicit common expansion basis.
    z = ("explicit zero", (0, 1, "constant", 0, 0, None))
    mass = ("mass", (0, 1, "constant", 2, 0, None))
    constant = ("constant", (0, 1, "constant", 0.1 / 1.5, 0, None))
    seasonal_c = ("seasonal C", (0, 1, "cosine", 0.02 / 1.5, 0, 1))
    seasonal_s = ("seasonal S", (0, 1, "sine", -0.03 / 1.5, 0, 1))
    built = _interval_coefficients(
        1,
        [([mass], [z]), ([constant, seasonal_c], [z]), ([z], [seasonal_s])],
        start=start,
        end=end,
        retain_metadata=True,
    )
    mean = model(
        "analytic",
        built.harmonics,
        gm=2,
        radius=6,
        errors={"calibrated": Harmonics([0, 0.004, 0], [0, 0, 0.002])},
    )
    # Monthly GM=8, radius=3 -> degree-1 factor 3. Degree 2 exists in
    # this source but not in the supplied mean, and must not be filled.
    solution = model(
        "monthly",
        Harmonics(
            [0.5, (cmean + 0.0001) / 3, 0, 99, 0, 0],
            [0, 0, (smean - 0.0002) / 3, 0, 0, 0],
        ),
        gm=8,
        radius=3,
        errors={"formal": Harmonics([0, 0.003, 0, 0, 0, 0], [0] * 6)},
    )
    snapshot = model(
        "midpoint",
        Harmonics([1, cpoint, 0, 11, 0, 0], [0, 0, spoint, 0, 0, 0]),
        gm=4,
        radius=2,
    )
    expected = (cmean, smean, cpoint, spoint)
    return solution, mean, snapshot, expected


def compare(monthly, means, snapshots, specification=None):
    return list(
        _monthly_residuals(
            monthly,
            means,
            snapshots,
            spec=spec() if specification is None else specification,
            reference_ellipsoid=SURFACE,
        )
    )


def test_curved_seasonal_interval_and_midpoint_distinct():
    solution, mean, snapshot, expected = case()
    cmean, smean, cpoint, spoint = expected
    coverage = (day(15), day(45))
    (r,) = compare(
        [("observed", coverage, day(25), solution)],
        [("observed", coverage, "interval-mean", mean)],
        [("observed", day(30), "instantaneous", snapshot)],
    )
    assert r.coverage == coverage == r.mean_coverage
    assert r.effective_epoch == day(25) and r.midpoint_epoch == day(30)
    assert r.monthly_solution is solution and r.interval_mean is mean
    assert r.midpoint_snapshot is snapshot
    assert (solution.degree, mean.degree, snapshot.degree) == (2, 1, 2)
    a, b = r.mean_comparison, r.midpoint_comparison
    for pair in (a, b):
        for field in pair:
            assert (field.first_degree, field.degree) == (1, 1)
            assert field.gm == 4 * GM and field.radius == 2 * u.m
            assert field.tide_system == "zero-tide"
        assert pair.residual.errors == {} and pair.residual.source is None
    assert r.specification.ellipsoid == SURFACE
    # The window mean formula is independently integrated above; tolerance
    # allows rounding from analytic integration, basis rescaling, subtraction.
    np.testing.assert_allclose(
        a.reference.coefficients.cosine, [0, cmean, 0], atol=3e-16, rtol=0
    )
    np.testing.assert_allclose(
        a.reference.coefficients.sine, [0, 0, smean], atol=3e-16, rtol=0
    )
    np.testing.assert_allclose(
        a.residual.coefficients.cosine, [0, 0.0001, 0], atol=3e-16, rtol=0
    )
    np.testing.assert_allclose(
        a.residual.coefficients.sine, [0, 0, -0.0002], atol=3e-16, rtol=0
    )
    np.testing.assert_allclose(
        b.residual.coefficients.cosine,
        [0, cmean + 0.0001 - cpoint, 0],
        atol=3e-16,
        rtol=0,
    )
    np.testing.assert_allclose(
        b.residual.coefficients.sine,
        [0, 0, smean - 0.0002 - spoint],
        atol=3e-16,
        rtol=0,
    )
    assert (
        abs(a.residual.coefficients.cosine[1] - b.residual.coefficients.cosine[1])
        > 1e-4
    )
    assert abs(a.residual.coefficients.sine[2] - b.residual.coefficients.sine[2]) > 1e-4
    assert a.monthly.errors["formal"].cosine[1] == pytest.approx(0.009, abs=2e-17)
    assert a.reference.errors["calibrated"].cosine[1] == pytest.approx(0.006, abs=2e-17)
    assert solution.source is a.monthly.source and mean.source is a.reference.source


def test_gaps_and_label_order_no_substitution():
    solution, mean, snapshot, _ = case()
    coverage = (day(15), day(45))
    rows = compare(
        [
            ("z", coverage, day(25), solution),
            ("gap", None, None, None),
            ("a", coverage, day(25), solution),
            ("no midpoint", coverage, day(25), solution),
        ],
        [
            ("a", None, None, None),
            ("gap", coverage, "interval-mean", mean),
            ("z", coverage, "interval-mean", mean),
            ("no midpoint", coverage, "interval-mean", mean),
        ],
        [
            ("gap", day(30), "instantaneous", snapshot),
            ("a", day(30), "instantaneous", snapshot),
            ("z", day(30), "instantaneous", snapshot),
            ("no midpoint", None, None, None),
        ],
    )
    assert [r.label for r in rows] == ["z", "gap", "a", "no midpoint"]
    missing = rows[1]
    assert (
        missing.monthly_solution is missing.coverage is missing.effective_epoch is None
    )
    assert missing.interval_mean is mean and missing.midpoint_snapshot is snapshot
    assert missing.mean_comparison is missing.midpoint_comparison is None
    assert rows[2].mean_comparison is None and rows[2].midpoint_comparison is not None
    assert rows[3].mean_comparison is not None and rows[3].midpoint_comparison is None


def test_utc_coverage_midpoint_includes_leap_second():
    solution, mean, snapshot, _ = case()
    start = Epoch.from_iso("2016-12-01", scale="utc")
    end = Epoch.from_iso("2017-01-01", scale="utc")
    coverage = (start, end)
    effective = Epoch.from_iso("2016-12-15", scale="utc")
    midpoint = Epoch.from_iso("2016-12-16T12:00:00.5", scale="utc")
    (r,) = compare(
        [("Dec", coverage, effective, solution)],
        [("Dec", coverage, "interval-mean", mean)],
        [("Dec", midpoint, "instantaneous", snapshot)],
    )
    assert int((end - start).nanoseconds) == (31 * 86400 + 1) * 10**9
    assert r.midpoint_epoch is midpoint
    with pytest.raises(ValueError, match="midpoint"):
        compare(
            [("Dec", coverage, effective, solution)],
            [("Dec", coverage, "interval-mean", mean)],
            [
                (
                    "Dec",
                    Epoch.from_iso("2016-12-16T12:00:00", scale="utc"),
                    "instantaneous",
                    snapshot,
                )
            ],
        )


def test_invalid_coverage_declared_kind_support_and_conventions():
    solution, mean, snapshot, _ = case()
    coverage = (day(15), day(45))
    month = [("x", coverage, day(25), solution)]
    means = [("x", coverage, "interval-mean", mean)]
    snapshots = [("x", day(30), "instantaneous", snapshot)]
    with pytest.raises(ValueError, match="coverage differs"):
        compare(month, [("x", (day(15), day(44)), "interval-mean", mean)], snapshots)
    with pytest.raises(ValueError, match="outside"):
        compare([("x", coverage, day(45), solution)], means, snapshots)
    with pytest.raises(ValueError, match="mean"):
        compare(month, [("x", coverage, "instantaneous", mean)], snapshots)
    with pytest.raises(ValueError, match="snapshot"):
        compare(month, means, [("x", day(30), "interval-mean", snapshot)])
    with pytest.raises(ValueError, match="epoch"):
        compare(
            month, means, [("x", day(30).to_scale("tai"), "instantaneous", snapshot)]
        )
    with pytest.raises(ValueError, match="support"):
        compare(month, means, snapshots, spec(max_degree=2))
    with pytest.raises(ValueError, match="reference"):
        compare(
            month,
            [("x", coverage, "interval-mean", replace(mean, tide_system="tide-free"))],
            snapshots,
        )
    with pytest.raises(ValueError):
        compare(month, means, snapshots, spec(complete=(True, False)))
    with pytest.raises(ValueError, match="labels"):
        compare(month, [], snapshots)
    with pytest.raises(ValueError, match="repeated"):
        compare(month + month, means, snapshots)
    with pytest.raises(ValueError, match="duration"):
        compare([("x", (day(45), day(15)), day(25), solution)], means, snapshots)


def test_unrepresentable_midpoint_and_omitted_degree_evidence():
    solution, mean, snapshot, _ = case()
    lo = day(15)
    coverage = (lo, lo + Interval(3))
    month = [("x", coverage, lo, solution)]
    means = [("x", coverage, "interval-mean", mean)]
    with pytest.raises(ValueError, match="midpoint"):
        compare(month, means, [("x", lo + Interval(1), "instantaneous", snapshot)])
    (r,) = compare(month, means, [("x", None, None, None)])
    assert r.mean_comparison is not None
    bad = replace(mean, source=ModelSource("missing", "a" * 64, notes=("omitted",)))
    with pytest.raises(ValueError, match="support"):
        compare(
            month, [("x", coverage, "interval-mean", bad)], [("x", None, None, None)]
        )
