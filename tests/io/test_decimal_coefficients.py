import math
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction

import pytest

from pygeoid.io._decimal_coefficients import _decimal_coefficient


@pytest.mark.parametrize(
    "token",
    [
        "1",
        "-2",
        "0.125",
        "1D-400",
        "1D+400",
        "1.7976931348623157e308",
        "4.9406564584124654e-324",
    ],
)
def test_exact(token):
    raw, m, e = _decimal_coefficient(token)
    assert raw == token and 0.5 <= abs(m) < 1
    exact = Fraction(Decimal(token.replace("D", "E")))
    represented = Fraction(m) * Fraction(2) ** e
    assert abs(represented - exact) <= abs(exact) * Fraction(1, 2**52)


def test_round_and_invalid():
    with localcontext() as ctx:
        ctx.prec = 100
        a = str(Decimal(1) + Decimal(2) ** -53)
        b = str(Decimal(1) + 3 * Decimal(2) ** -53)
    assert _decimal_coefficient(a)[1:] == (0.5, 1)
    assert _decimal_coefficient(b)[1:] == (math.nextafter(math.nextafter(0.5, 1), 1), 1)
    assert math.copysign(1, _decimal_coefficient("-0D10", error=True).mantissa) == -1
    for t in ("NaN", "inf", "1_0", "1E100001", "1E99999999999999999999999999", "--1"):
        with pytest.raises((ValueError, ArithmeticError)):
            _decimal_coefficient(t)
    with pytest.raises(ValueError, match="Negative"):
        _decimal_coefficient("-1e-400", error=True)


def test_exponent_budget_before_decimal_conversion():
    with localcontext() as context:
        for trap in [True, False]:
            context.traps[InvalidOperation] = trap
            with pytest.raises(ValueError, match="exponent"):
                _decimal_coefficient("0D-" + "9" * 50)
