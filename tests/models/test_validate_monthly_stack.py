from dataclasses import replace

import pytest
from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel
from pygeoid.models._monthly_stack import _monthly_stack


def test_gap():
    m = GravityModel(
        name="M",
        body="Earth",
        frame="F",
        tide_system="zero-tide",
        gm=1 * u.m**3 / u.s**2,
        radius=1 * u.m,
        coefficients=Harmonics([1, 2, 3], [0, 0, 4]),
    )
    kw = dict(min_degree=1, max_degree=1, complete=True)
    rows = list(_monthly_stack([("Jan", m), ("Feb", None), ("Mar", m)], **kw))
    assert rows[1] == ("Feb", None)
    assert rows[0][1].first_degree == 1
    for bad in ([("Jan", m), ("Jan", m)], [("Jan", m), ("Feb", replace(m, frame="G"))]):
        with pytest.raises(ValueError):
            list(_monthly_stack(bad, **kw))
    with pytest.raises(ValueError):
        list(_monthly_stack([("Jan", None)], min_degree=2, max_degree=1, complete=True))
