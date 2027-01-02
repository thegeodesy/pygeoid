from datetime import datetime, timedelta
from fractions import Fraction

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._glacial_interval import _glacial_interval
from pygeoid.models._rate_reference import _rate_reference
from pygeoid.models._reference_period import _reference_period


def test_centre_actual_exposure_on_unequal_calendar_coverage():
    # Jan 2020 has 31 days; leap February has 29. Actual observed
    # exposure centroids are different from calendar midpoints.
    model = GravityModel(
        name="Synthetic",
        body="Earth",
        frame="CE",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([0, 0, 0], [0, 0, 0]),
    )
    c = np.array([0.5, 0, -0.25]) / u.day
    s = np.array([0, 0, 0.125]) / u.day

    # Independent duration integrals: Jan arcs [0,2], [10,14]
    # give (2*1+4*12)/6 = 25/3 days; Feb [31,35] gives 33.
    # Calendar weighting 31:29 (not arc coverage 6:4).
    centroids = (Fraction(25, 3), Fraction(33))
    mean = (31 * centroids[0] + 29 * centroids[1]) / 60
    elapsed = np.array([float(t - mean) for t in centroids])
    expected_c = -elapsed[:, None] * c.magnitude
    expected_s = -elapsed[:, None] * s.magnitude

    def solve(origin, reference):
        def day(n):
            return origin + timedelta(days=n)

        rows = [
            (
                "jan",
                model,
                day(0),
                day(31),
                (("early", day(0), day(2)), ("late", day(10), day(14))),
                (),
            ),
            ("feb", model, day(31), day(60), (("early", day(31), day(35)),), ()),
            ("gap", None, day(60), day(91), (), ()),
        ]
        convention = dict(
            reference=reference,
            window=(day(0), day(91)),
            year_days=365.25,
            date_convention="civil-naive",
            frame=model.frame,
            body=model.body,
            gm=model.gm,
            radius=model.radius,
            tide_system=model.tide_system,
            identity="synthetic rate",
        )
        baseline = dict(
            start=day(0), end=day(60), weighting="duration", gap_policy="skip"
        )
        corrected, audit = _glacial_interval(rows, c, s, **convention)
        assert [item[1]["coverage_days"] for item in audit[:2]] == [6, 4]
        assert audit[2][1] is None
        # Independently specified exact civil centroids, not obtained by
        # rounding the interval audit timestamps.
        epochs = [day(8) + timedelta(hours=8), day(33), None]
        point_rows = [
            (key, m, lo, hi, epoch, prior)
            for (key, m, lo, hi, _, prior), epoch in zip(rows, epochs, strict=True)
        ]
        centred = _rate_reference(point_rows, c, s, **convention, **baseline)
        reverse, _, _ = _reference_period(corrected, **baseline)
        assert centred.monthly[3][2] == ("gap", None)
        assert reverse[3][2] == ("gap", None)
        np.testing.assert_allclose(
            centred.monthly[1], [31 / 60, 29 / 60], atol=2e-16, rtol=0
        )
        for result in (centred.monthly, reverse):
            for channel, expected in (("cosine", expected_c), ("sine", expected_s)):
                actual = np.array(
                    [getattr(m.coefficients, channel) for _, m in result[3][:2]]
                )
                np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
                np.testing.assert_allclose(
                    np.array([31 / 60, 29 / 60]) @ actual, 0, atol=2e-14, rtol=0
                )
        with pytest.raises(ValueError, match="Overlapping"):
            a = rows[0]
            overlap = a[:4] + (a[4] + (("overlap", day(1), day(3)),), a[5])
            _glacial_interval([overlap], c, s, **convention)
        return centred

    t = datetime(2020, 1, 1)
    first = solve(t, t)
    shift = timedelta(days=7)
    shifted = solve(t + shift, t + shift)
    for (_, a), (_, b) in zip(
        first.monthly[3][:2], shifted.monthly[3][:2], strict=True
    ):
        np.testing.assert_array_equal(a.coefficients.cosine, b.coefficients.cosine)
        np.testing.assert_array_equal(a.coefficients.sine, b.coefficients.sine)
