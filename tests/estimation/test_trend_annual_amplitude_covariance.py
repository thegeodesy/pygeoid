from datetime import datetime, timedelta

import numpy as np
import pytest
from thegeodesy import u

from pygeoid.estimation._monthly_trends import _monthly_trends


def test_irregular_site_responses():
    dates = [
        datetime(2020, m, d)
        for m, d in ((1, 3), (2, 7), (4, 15), (6, 1), (8, 17), (9, 11), (11, 24))
    ]
    dates += [datetime(2021, m, d) for m, d in ((1, 9), (4, 11), (7, 25))]
    reference = dates[2]
    time = np.array([(d - reference).days / 365.25 for d in dates])
    design = np.column_stack(
        (np.ones(len(time)), time, np.sin(2 * np.pi * time), np.cos(2 * np.pi * time))
    )
    # Known coefficient response directions, two highly correlated outputs,
    # one shared offset that must not affect rate, amplitude or phase.
    beta = np.array([4, 2, 3, 4.0])
    modes = np.array([[0, 0, 10], [1, 0.9, 0], [2, 2.1, 0], [-1, -1.1, 0]])
    y = design @ beta
    R = design @ modes
    valid1 = np.ones(len(time), bool)
    valid2 = valid1.copy()
    valid2[[1, 5, 8]] = False
    second_y = y.copy()
    second_y[~valid2] = np.nan
    second_R = R.copy()
    second_R[~valid2] = np.nan
    # High weights ensure original phase is resolved.
    w = np.full(len(time), 100.0)
    labels = ("shared", "near", "offset")
    kw = dict(
        months=[(d.year, d.month) for d in dates],
        epochs=dates,
        windows=[(d - timedelta(days=1), d + timedelta(days=1)) for d in dates],
        reference=reference,
        max_sites=3,
    )
    source = {
        "A": {key: R[:, i] * u.mm for i, key in enumerate(labels)},
        "B": {key: (second_R[:, i] * 0.001) * u.m for i, key in enumerate(labels)},
        "zero": {key: R[:, i] * u.mm for i, key in enumerate(labels)},
    }
    rows = [
        ("A", y * u.mm, w, valid1),
        ("B", second_y * u.mm, w, valid2),
        ("zero", (design @ np.array([4, 2, 0, 0])) * u.mm, w, valid1),
    ]
    result = list(_monthly_trends(rows, source_responses=source, **kw))
    expected = np.array(
        [
            [1, 0.9, 0],
            [(3 * 2 - 4) / 5, (3 * 2.1 - 4 * 1.1) / 5, 0],
            [(-4 * 2 - 3) / 25, (-4 * 2.1 - 3 * 1.1) / 25, 0],
        ]
    )
    output_units = (u.mm / u.year, u.mm, u.rad)
    fields = ("rate", "amplitude", "phase")
    for (site, dated, reason), valid in zip(result[:2], (valid1, valid2), strict=True):
        assert reason is None
        r = dated[-1]
        assert r.reference == reference and r.sources == labels
        assert r.phase.m_as(u.rad) == pytest.approx(np.arctan2(4, 3), abs=1e-13)
        np.testing.assert_allclose(
            [r.rate.m_as(output_units[0]), r.amplitude.m_as(output_units[1])],
            [2, 5],
            rtol=0,
            atol=1e-12,
        )
        for i, field in enumerate(fields):
            np.testing.assert_allclose(
                r.responses[field].m_as(output_units[i]),
                expected[i],
                atol=2e-12,
                rtol=0,
            )
            for j, other in enumerate(fields):
                actual = r.covariance[field, other].m_as(
                    output_units[i] * output_units[j]
                )
                assert actual == pytest.approx(
                    expected[i] @ expected[j], abs=2e-12, rel=0
                )

        # Independent central perturbations of observations and direct refit.
        def outputs(x):
            return np.array([x[1], np.hypot(*x[2:]), np.arctan2(x[3], x[2])])

        h = 1e-5
        weighted_design = design[valid] * np.sqrt(w[valid, None])

        def refit(values):
            return np.linalg.lstsq(
                weighted_design, values[valid] * np.sqrt(w[valid]), rcond=None
            )[0]

        fd = np.column_stack(
            [
                (outputs(refit(y + h * v)) - outputs(refit(y - h * v))) / (2 * h)
                for v in R.T
            ]
        )
        np.testing.assert_allclose(fd, expected, rtol=0, atol=3e-10)
        assert site in ("A", "B")
    z = result[2][1][-1]
    assert z.phase is None and z.responses["phase"] is None
    assert z.responses["amplitude"] is None
    assert set(z.covariance) == {("rate", "rate")}
    # The formal fit alone resolves the direction, but explicit large mode
    # uncertainty must not be turned into an informative phase.
    unresolved = list(
        _monthly_trends(
            rows[:1], source_responses={"A": {"large": R[:, 0] * 10 * u.mm}}, **kw
        )
    )[0][1][-1]
    assert unresolved.phase is None and unresolved.responses["phase"] is None
    assert unresolved.responses["amplitude"] is not None
    # An insufficient site remains explicitly missing, even with modes.
    insufficient = ("A", y * u.mm, w, np.arange(len(y)) < 3)
    assert (
        list(
            _monthly_trends([insufficient], source_responses={"A": source["A"]}, **kw)
        )[0][1]
        is None
    )
    assert len(list(_monthly_trends(rows[:1], **kw))[0][1]) == 5
    with pytest.raises(ValueError):
        list(
            _monthly_trends(
                rows[:1], source_responses={"A": {"x": np.ones(2) * u.mm}}, **kw
            )
        )
