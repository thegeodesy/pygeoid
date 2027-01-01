import csv
from io import StringIO

import pytest
from thegeodesy import u

from pygeoid.io._field_exchange import _field_exchange


def test_exchange():
    a = ({"ids": "x", "latitude": 1 * u.deg, "missing": False}, (0.1 * u.m,))
    b = ({"ids": "y", "latitude": 2 * u.deg, "missing": True}, (9 * u.m,))
    kw = dict(
        coordinates={"latitude": u.deg},
        quantities={"N": u.cm},
        missing="NA",
        expected_rows=2,
    )
    s = StringIO()
    assert _field_exchange(s, [[a], [b]], **kw) == 2
    table = list(csv.reader(StringIO(s.getvalue())))
    assert table[1:] == [["x", "1.0", "10.0"], ["y", "2.0", "NA"]]
    with pytest.raises(ValueError):
        _field_exchange(StringIO(), [[a], [a]], **kw)
    with pytest.raises(ValueError):
        _field_exchange(StringIO(), [[a], [(b[0] | dict(missing="False"), b[1])]], **kw)
    with pytest.raises(ValueError):
        _field_exchange(StringIO(), [[a], [b]], **(kw | dict(missing="10.0")))
