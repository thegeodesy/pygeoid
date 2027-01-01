from inspect import signature

import numpy as np
import pytest
from thegeodesy.numerics import Harmonics

from pygeoid.io._icgem import _ERRORS
from pygeoid.io._unnormalised_rows import _unnormalised_rows


@pytest.mark.parametrize("layout", list(_ERRORS))
def test_conversion(layout):
    names = _ERRORS[layout]
    extra = ["2", "3"] * len(names)
    rows = [
        ["gfc", "0", "0", "1", "0", *extra],
        ["gfc", "1", "0", "-2", "0", *extra],
        ["gfc", "1", "1", "3", "-6", *extra],
    ]
    if (
        not hasattr(Harmonics, "from_packed")
        or "exponents" not in signature(Harmonics.from_packed).parameters
    ):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            _unnormalised_rows(rows, degree=1, errors=layout)
        return
    h, errors = _unnormalised_rows(rows, degree=1, errors=layout, csphase=True)
    np.testing.assert_allclose(
        h.cosine, [1, -2 / np.sqrt(3), -3 / np.sqrt(3)], rtol=2e-15
    )
    np.testing.assert_allclose(h.sine, [0, 0, 6 / np.sqrt(3)], rtol=2e-15)
    for s in errors.values():
        np.testing.assert_allclose(
            s.cosine, [2, 2 / np.sqrt(3), 2 / np.sqrt(3)], rtol=2e-15
        )
        assert s.sine[0] == s.sine[1] == 0
    with pytest.raises(ValueError):
        _unnormalised_rows(rows[:-1], degree=1, errors=layout)
    with pytest.raises(FloatingPointError):
        _unnormalised_rows([["gfc", "0", "0", "1D-400", "0"]], degree=0, errors="no")


def test_recover_sectorial_before_binary64_rounding():
    from decimal import Decimal, localcontext
    from math import factorial

    if (
        not hasattr(Harmonics, "from_packed")
        or "exponents" not in signature(Harmonics.from_packed).parameters
    ):
        with pytest.raises(NotImplementedError, match="0.0.22"):
            _unnormalised_rows([], degree=40, errors="no")
        return
    n = 40
    rows = [
        ["gfc", str(degree), str(order), "0", "0"]
        for degree in range(n + 1)
        for order in range(degree + 1)
    ]
    rows[-1][-2:] = ["1D-330", "-1D-330"]
    h, _ = _unnormalised_rows(rows, degree=n, errors="no")
    # At m = n, divide by sqrt(2(2n+1)/(2n)!). Allow a few
    # rounding steps per degree in the scaled recurrence.
    with localcontext() as ctx:
        ctx.prec = 60
        expected = float(
            Decimal("1e-330") * (Decimal(factorial(2 * n)) / (2 * (2 * n + 1))).sqrt()
        )
    np.testing.assert_allclose(
        [h.cosine[-1], h.sine[-1]],
        [expected, -expected],
        rtol=3 * n * np.finfo(float).eps,
        atol=0,
    )
