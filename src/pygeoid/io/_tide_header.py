"""Validate pre-tokenised ocean tide declarations and sparse Love numbers."""

from thegeodesy import u

from ._icgem import _integer, _number
from ._tide_fields import _tide_fields


def _tide_header(declarations, love_rows):
    """Return declared strings and effective quantities, retaining sparse degrees."""
    required = {
        "product_type",
        "modelname",
        "earth_gravity_constant",
        "radius",
        "max_degree",
        "errors",
    }
    optional = {"norm", "water_density"}
    declared = {}
    for row in declarations:
        if not row or row[0] not in required | optional:
            raise ValueError("Unknown tide declaration")
        if len(row) < 2 or row[0] in declared:
            raise ValueError("Missing or repeated tide declaration")
        declared[row[0]] = row[1]
    if not required <= declared.keys() or declared["product_type"] != "ocean_tides":
        raise ValueError("Missing or incompatible ocean_tides product")
    if not isinstance(declared["modelname"], str) or not declared["modelname"].strip():
        raise ValueError("Missing tide model name")
    norm = declared.get("norm", "fully_normalized")
    errors = declared["errors"]
    if norm not in ("fully_normalized", "unnormalized") or errors not in (
        "no",
        "formal",
        "calibrated",
    ):
        raise ValueError("Invalid tide conventions")
    gm, radius, density = map(
        _number,
        (
            declared["earth_gravity_constant"],
            declared["radius"],
            declared.get("water_density", "1025"),
        ),
    )
    if min(gm, radius, density) <= 0:
        raise ValueError("Expected positive physical constants")
    degree = _integer(declared["max_degree"])
    love = {}
    for row in love_rows:
        if not row or row[0] != "lovnr":
            raise ValueError("Expected lovnr record")
        fields = _tide_fields(row[:3], errors=errors)  # Ignore trailing comments.
        n = _integer(fields["degree"])
        if n > degree or n in love:
            raise ValueError("Invalid or repeated Love number degree")
        love[n] = _number(fields["love_number"])
    return dict(
        declared=declared,
        gm=gm * u.m**3 / u.s**2,
        radius=radius * u.m,
        water_density=density * u.kg / u.m**3,
        degree=degree,
        errors=errors,
        norm=norm,
        love=love,
    )
