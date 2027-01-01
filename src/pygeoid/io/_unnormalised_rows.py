"""Optional conversion of complete unnormalised static coefficient rows."""

from inspect import signature

import numpy as np
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from ._decimal_coefficients import _decimal_coefficient
from ._icgem import _ERRORS, _integer


def _unnormalised_rows(rows, *, degree, errors, csphase=False):
    """Decode already tokenised gfc rows; caller retains original lexemes."""
    if (
        not hasattr(Harmonics, "from_packed")
        or "exponents" not in signature(Harmonics.from_packed).parameters
    ):
        raise NotImplementedError("Scaled packed conversion requires thegeodesy 0.0.22")
    if type(degree) is not int or not 0 <= degree <= 2190 or errors not in _ERRORS:
        raise ValueError("Invalid declaration")
    names = _ERRORS[errors]
    count = harmonic_size(degree)
    v = np.zeros((2 * (1 + len(names)), count))
    e = np.zeros(v.shape, dtype=np.int32)
    seen = np.zeros(count, bool)
    for raw in rows:
        if not raw or raw[0] != "gfc" or len(raw) < 3 + len(v):
            raise ValueError("Incomplete gfc row")
        n, m = map(_integer, raw[1:3])
        if m > n or n > degree:
            raise ValueError("Invalid coefficient identity")
        i = harmonic_index(n, m)
        if seen[i]:
            raise ValueError("Duplicate coefficient")
        seen[i] = True
        for j, token in enumerate(raw[3 : 3 + len(v)]):
            _, f, p = _decimal_coefficient(token, error=j >= 2)
            if m == 0 and j % 2:
                if j == 1 and f:
                    raise ValueError("Nonzero zonal sine")
                continue
            v[j, i], e[j, i] = f, p
    if not seen.all():
        raise ValueError("Incomplete support")
    result = [
        Harmonics.from_packed(
            *v[j : j + 2],
            normalisation="unnormalised",
            csphase=csphase if j == 0 else False,
            exponents=tuple(e[j : j + 2]),
        )
        for j in range(0, len(v), 2)
    ]
    return result[0], dict(zip(names, result[1:], strict=True))
