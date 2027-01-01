"""Inspect raw amplitude and phase fields without implied conversion."""

import re

from ._icgem import _integer, _number
from ._tide_fields import _tide_fields


def _amplitude_phase(records, *, errors, max_degree):
    """Keep signed direction, exact phase lexeme and source error convention."""
    if (
        errors not in ("no", "calibrated", "formal")
        or type(max_degree) is not int
        or max_degree < 0
    ):
        raise ValueError("Invalid tide declarations")
    out = {}
    width = 7 if errors == "no" else 9
    for location, tokens in records:
        raw = tuple(tokens)
        if not raw or raw[0] not in ("oap", "aap", "cap"):
            raise ValueError("Expected AP series")
        f = _tide_fields(raw[:width], errors=errors)
        n, m = map(_integer, (f["degree"], f["order"]))
        if (
            m > n
            or n > max_degree
            or not re.fullmatch(r"[+-]?[0-9]+\.[0-9]+", f["doodson"])
        ):
            raise ValueError("Invalid identity")
        key = raw[0], n, m, f["direction"], f["doodson"]
        if key in out:
            raise ValueError("Duplicate constituent")
        a, p = map(_number, (f["A"], f["P"]))
        if a < 0:
            raise ValueError("Negative amplitude")
        sigma = (
            None
            if errors == "no"
            else tuple(map(_number, (f["sigma_A"], f["sigma_P"])))
        )
        if sigma is not None and min(sigma) < 0:
            raise ValueError("Negative error")
        out[key] = dict(
            raw=raw,
            location=location,
            amplitude=a,
            phase_token=f["P"],
            phase=p,
            active_phase=a != 0,
            sigma=sigma,
            errors=errors,
            conversion="inspection only",
        )
    return out
