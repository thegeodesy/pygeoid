"""Decode only explicitly declared point-row layouts."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite


@dataclass(frozen=True, slots=True)
class _PointRow:
    row: int
    identifier: str | None
    latitude: float
    longitude: float
    height: float | None


def _decode_point_rows(
    lines,
    *,
    identifier,
    axis_order,
    height,
    delimiter,
    longitude_bounds,
    duplicate_ids,
    latitude_limit=90,
):
    """Decode ordered decimal values without a frame or unit conversion.

    delimiter is 'whitespace', comma, semicolon or tab. Identifier,
    height and axis order must be declared; missing height remains None.
    duplicate_ids must be 'allow' or 'reject'. Bounds are inclusive.
    Use degrees and metres by default. For radian coordinates pass
    limits expressed in radians for both latitude and longitude.
    """
    if (
        type(identifier) is not bool
        or type(height) is not bool
        or axis_order not in ("lat-lon", "lon-lat")
        or delimiter not in ("whitespace", ",", ";", "\t")
        or duplicate_ids not in ("allow", "reject")
    ):
        raise ValueError("Invalid explicit point layout")
    lo, hi = longitude_bounds
    if not isfinite(lo) or not isfinite(hi) or lo >= hi or hi - lo > 360:
        raise ValueError("Invalid longitude bounds")
    lower, upper = Decimal(str(lo)), Decimal(str(hi))
    limit = Decimal(str(latitude_limit))
    seen = set()
    out = []
    for i, line in enumerate(lines, 1):
        try:
            tokens = (
                line.split()
                if delimiter == "whitespace"
                else [part.strip() for part in line.rstrip("\r\n").split(delimiter)]
            )
            if len(tokens) != 2 + identifier + height or any(not x for x in tokens):
                raise ValueError("Wrong arity or ambiguous delimiter")
            ident = tokens.pop(0) if identifier else None
            if ident is not None and (any(c.isspace() or c in ",;" for c in ident)):
                raise ValueError("Ambiguous identifier delimiter")
            if ident is not None and ident in seen and duplicate_ids == "reject":
                raise ValueError("Duplicate identifier")
            pattern = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
            if any(not re.fullmatch(pattern, t) for t in tokens):
                raise ValueError("Invalid decimal coordinate")
            # Test the decimal bounds before rounding an out-of-range value
            # onto a pole or the limiting meridian.
            decimals = tuple(map(Decimal, tokens))
            values = list(map(float, decimals))
            if not all(isfinite(x) for x in values):
                raise ValueError("Nonfinite coordinate")
            if any(x and not value for x, value in zip(decimals, values, strict=True)):
                raise ValueError("Coordinate underflows binary64")
            a, b = decimals[:2]
            lat, lon = (a, b) if axis_order == "lat-lon" else (b, a)
            if not -limit <= lat <= limit or not lower <= lon <= upper:
                raise ValueError("Coordinate outside declared bounds")
            out.append(
                _PointRow(
                    i, ident, float(lat), float(lon), values[2] if height else None
                )
            )
            if ident is not None:
                seen.add(ident)
        except InvalidOperation as exc:
            raise ValueError(f"Point row {i}: Invalid decimal coordinate") from exc
        except ValueError as exc:
            raise ValueError(f"Point row {i}: {exc}") from exc
    return tuple(out)
