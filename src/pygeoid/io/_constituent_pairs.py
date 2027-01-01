"""Independent identities of pre-tokenised ocean/atmosphere CS pairs."""

import re
from numbers import Integral

from ._icgem import _integer, _number
from ._tide_fields import _tide_fields


def _constituent_pairs(records, *, errors, max_degree):
    """Return keyed raw records and decoded pairs, including zonal terms.

    records are (location, token sequence) pairs. Doodson identifiers remain
    textual. Retain both quadratures for order zero. Any interpretation of
    inactive terms requires a separate tidal convention.
    """
    if (
        not isinstance(max_degree, Integral)
        or isinstance(max_degree, bool)
        or max_degree < 0
        or errors not in ("no", "formal", "calibrated")
    ):
        raise ValueError("Invalid tide declarations")
    # Keep comments in raw, outside the required field layout.
    width = 7 if errors == "no" else 9
    out = {}
    for location, tokens in records:
        raw = tuple(tokens)
        try:
            if not raw or raw[0] not in ("ocs", "acs", "ccs"):
                raise ValueError("Expected CS tide series")
            f = _tide_fields(raw[:width], errors=errors)
            n, m = map(_integer, (f["degree"], f["order"]))
            if (
                m > n
                or n > max_degree
                or not re.fullmatch(r"[+-]?[0-9]+\.[0-9]+", f["doodson"])
            ):
                raise ValueError("Invalid degree/order or Doodson identifier")
            key = (raw[0], n, m, f["direction"], f["doodson"])
            if key in out:
                raise ValueError("Duplicate constituent")
            values = tuple(map(_number, (f["C"], f["S"])))
            sigma = (
                None
                if errors == "no"
                else tuple(map(_number, (f["sigma_C"], f["sigma_S"])))
            )
            if sigma is not None and min(sigma) < 0:
                raise ValueError("Negative standard error")
            out[key] = dict(
                raw=raw,
                location=location,
                values=values,
                sigma=sigma,
                zonal=m == 0,
                errors=errors,
            )
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc
    return out
