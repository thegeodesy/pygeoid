import pytest

from pygeoid.models._epoch_coefficients import _epoch_coefficients


def test_epoch():
    a = (
        2020,
        2021,
        [1, 0],
        [("linear", [2, 0], 2020, None), ("linear", [-2, 0], 2020, None)],
    )
    b = (2021, 2022, [3, 0], [])
    kw = dict(year=2020 + 59 / 366, convention="calendar fraction")
    h, w = _epoch_coefficients(0, [[a, b]], **kw)
    assert h.cosine.tolist() == [1]
    assert w[0][0] == w[0][1]
    assert _epoch_coefficients(0, [[a, b]], **(kw | dict(year=2021)))[
        0
    ].cosine.tolist() == [3]
    with pytest.raises(ValueError):
        _epoch_coefficients(0, [[a, a]], **kw)


@pytest.mark.parametrize("other", [(None, 1), (0, 0), (1, 3)])
def test_invalid_unselected_window(other):
    selected = (0, 2, [1, 0], ())
    bad = (*other, [2, 0], ())
    with pytest.raises(ValueError):
        _epoch_coefficients(
            0, [[selected, bad]], year=0, convention="calendar fraction"
        )
