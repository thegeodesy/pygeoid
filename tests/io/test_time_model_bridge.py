from math import cos, pi, sin

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.io._record_index import _record_index
from pygeoid.io._temporal_source import _temporal_source
from pygeoid.models import GlobalGravityModel
from pygeoid.models._monthly_stack import _monthly_stack
from pygeoid.models._temporal_factors import _temporal_sum


def test_index_to_temporal_and_supplied_monthly(tmp_path):
    raw = """format icgem1.0
errors no
max_degree 1
end_of_head
gfc 0 0 1 0
gfct 1 0 2 0 20200101
trnd 1 0 3 0
asin 1 0 4 0 1
gfct 1 1 5 6 20210101
acos 1 1 -1 2 2
"""
    path = tmp_path / "temporal.gfc"
    path.write_text(raw)
    kw = dict(source_limit=1000, content_limit=1000, line_limit=100, index_limit=1000)
    with _record_index(path, **kw) as idx:
        _, _, terms, _ = _temporal_source(idx)
        assert terms[1, 0]["gfct", None]["date"].raw == "20200101"
        assert terms[1, 1]["gfct", None]["date"].raw == "20210101"

        def evaluate(year):
            c = [1.0]
            s = [0.0]
            # Explicit calendar-year origin at January 1 for each coefficient.
            for order, origin in ((0, 2020), (1, 2021)):
                group = terms[1, order]
                base = group["gfct", None]
                kinds = dict(trnd="linear", asin="sine", acos="cosine")
                supplied = [
                    (kinds[k], (v["C"], v["S"]), origin, p)
                    for (k, p), v in group.items()
                    if k != "gfct"
                ]
                result, _ = _temporal_sum((base["C"], base["S"]), supplied, year=year)
                c.append(result[0])
                s.append(result[1])
            return np.array(c), np.array(s)

        for year in (2020.25, 2021.5, 2022.125):
            c, s = evaluate(year)
            np.testing.assert_allclose(
                c,
                [
                    1,
                    2 + 3 * (year - 2020) + 4 * sin(2 * pi * (year - 2020)),
                    5 - cos(pi * (year - 2021)),
                ],
                rtol=0,
                atol=1e-13,
            )
            np.testing.assert_allclose(
                s, [0, 0, 6 + 2 * cos(pi * (year - 2021))], rtol=0, atol=1e-13
            )
        c, s = evaluate(2021.5)
        c2, s2 = evaluate(2021.25)
    mk = dict(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=8 * u.m**3 / u.s**2,
        radius=2 * u.m,
    )
    model = GlobalGravityModel(**mk, coefficients=Harmonics(c, s))
    monthly = GlobalGravityModel(**mk, coefficients=Harmonics(c2, s2))
    rows = list(
        _monthly_stack(
            [("2021-06", model), ("2021-07", None), ("2021-08", monthly)],
            min_degree=0,
            max_degree=1,
            complete=True,
        )
    )
    assert rows[1] == ("2021-07", None)
    np.testing.assert_allclose(
        rows[0][1].coefficients.cosine - rows[2][1].coefficients.cosine,
        c - c2,
        rtol=0,
        atol=1e-13,
    )
    path.write_text(raw + "asin 1 0 9 0 1\n")
    with _record_index(path, **kw) as idx, pytest.raises(ValueError, match="Duplicate"):
        _temporal_source(idx)
