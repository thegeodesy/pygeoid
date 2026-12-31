from datetime import date, datetime, timedelta

import pytest

from pygeoid.io._icgem_dates import _decode_date


def test_civil():
    assert _decode_date("00040229").civil == date(4, 2, 29)
    assert type(_decode_date("20040229").civil) is date
    assert _decode_date("20040229.0000").civil == datetime(2004, 2, 29)
    a = _decode_date("20041231.2359")
    b = _decode_date("20050101.0000")
    assert b.civil - a.civil == timedelta(minutes=1)
    assert a.raw == "20041231.2359"


@pytest.mark.parametrize(
    "token",
    [
        "20041226.0060",
        "19000229",
        "20041226.2400",
        "20041226.000",
        "20041226.000001",
        "20041226Z",
        "20041301",
    ],
)
def test_invalid(token):
    with pytest.raises(ValueError) as exc:
        _decode_date(token)
    assert repr(token) in str(exc.value)
