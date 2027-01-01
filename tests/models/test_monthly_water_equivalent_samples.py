from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import earth, u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._monthly_mean import _monthly_mean
from pygeoid.models._water_field import _monthly_water_field


def test_monthly_water():
    a = GravityModel(
        name="A",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
        coefficients=Harmonics([3, 0, 0, 0, 0, 2], [0] * 6),
    )
    b = replace(a, coefficients=Harmonics([3, 0, 0, 0, 0, 0], [0] * 6))
    _, _, _, anomalies, _ = _monthly_mean(
        [("A", a, 1), ("gap", None, 1), ("B", b, 1)], gap_policy="skip"
    )
    rows = [
        (key, m, None if m is None else [False, key == "B"]) for key, m in anomalies
    ]
    kw = dict(
        reference_identity="ref",
        complete=True,
        frame="F",
        normalisation="4pi",
        radius=a.radius,
        mean_density=3 * u.kg / u.m**3,
        density=1 * u.kg / u.m**3,
        k_prime=[0, 0, -0.5],
        degree_zero="include",
        degree_one="exclude",
        ids=("equator", "pole"),
        block_size=1,
        body="Earth",
        tide_system="zero-tide",
    )

    def series(rows):
        return _monthly_water_field(rows, [0, 90] * u.deg, [0, 0] * u.deg, **kw)

    source = series(rows)
    if not hasattr(earth, "inverse_surface_load_coefficients"):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            next(source)
        return
    first = next(source)
    assert first[:3] == ("A", "ref", kw["ids"])
    # Common C00 cancels exactly; C22 residual ±1. Inverse factor 20 m;
    # normalised P22 at equator sqrt(15)/2, at pole 0.
    np.testing.assert_allclose(
        first[3].m_as(u.m), [10 * np.sqrt(15), 0], atol=1e-13, rtol=0
    )
    assert next(source) == ("gap", "ref", kw["ids"], None, None)
    last = next(source)
    np.testing.assert_allclose(
        last[3].m_as(u.m), [-10 * np.sqrt(15), np.nan], atol=1e-13, rtol=0
    )
    assert last[4].tolist() == [False, True]
    with pytest.raises(StopIteration):
        next(source)
    with pytest.raises(ValueError):
        list(
            series(
                [
                    rows[0],
                    (
                        "invalid",
                        replace(rows[0][1], tide_system="mean-tide"),
                        [False, False],
                    ),
                ]
            )
        )
    with pytest.raises(ValueError):
        list(series([rows[0], rows[0]]))

    # Actual month identities must survive the monthly reference workflow.
    dated = [((2024, i), m, flags) for i, (_, m, flags) in enumerate(rows, 1)]
    assert [item[0] for item in series(dated)] == [(2024, 1), (2024, 2), (2024, 3)]
    with pytest.raises(ValueError):
        list(series([((2024, 13), None, None)]))
