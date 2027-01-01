"""Canonical static coefficient text, without file or archive policy."""

import re

import numpy as np
from thegeodesy.numerics import harmonic_index

from pygeoid.models import GlobalGravityModel

# The static reader records defaults and declarations in addition to the
# source identity. Other notes may carry evidence of incomplete support.
_DECLARATION = re.compile(
    r"Maximum degree [0-9]+|Fully normalised \(declared\)|"
    r"Fully normalised \(ICGEM default\)|"
    r"Tide system (?:unknown|tide_free|zero_tide|mean_tide)|"
    r"Errors (?:no|formal|calibrated|calibrated_and_formal)|"
    r"Selected content SHA-256 [0-9a-f]{64}"
)


def _encode_static_gfc(model, stream, *, metadata):
    """Write canonical ASCII GFC bytes for an explicitly complete model.

    metadata must be 'reject' or 'omit'; omission accepts loss of frame
    and source identity only. Source omissions/inactive sigmas are not
    representable and are rejected even under omission policy. Unknown
    source notes also require review before writing.
    """
    if (
        not isinstance(model, GlobalGravityModel)
        or model.body != "Earth"
        or model.first_degree != 0
        or model.degree > 2190
    ):
        raise ValueError("Expected complete supported static Earth model")
    if metadata not in ("reject", "omit"):
        raise ValueError("Explicit metadata policy required")
    if metadata == "reject" and (model.frame is not None or model.source is not None):
        raise ValueError("Unrepresentable metadata")
    if model.source is not None and any(
        not _DECLARATION.fullmatch(note) for note in model.source.notes
    ):
        raise ValueError(
            "Unrepresentable source notes or uncertain coefficient support"
        )
    if (
        len("modelname ") + len(model.name) + 1 > 65536
        or not model.name.isascii()
        or not model.name.isprintable()
        or " " in model.name
    ):
        raise ValueError("Unrepresentable model name")
    names = tuple(k for k in ("calibrated", "formal") if k in model.errors)
    series = (model.coefficients, *(model.errors[key] for key in names))
    for item in series:
        if not np.isfinite(item.cosine).all() or not np.isfinite(item.sine).all():
            raise ValueError("Nonfinite coefficient")
    tide = (
        "unknown" if model.tide_system is None else model.tide_system.replace("-", "_")
    )
    if tide not in ("unknown", "zero_tide", "tide_free", "mean_tide"):
        raise ValueError("Unsupported tide system")
    header = (
        f"modelname {model.name}\nproduct_type gravity_field\n"
        f"earth_gravity_constant {float(model.gm.magnitude)!r}\n"
        f"radius {float(model.radius.magnitude)!r}\nmax_degree {model.degree}\n"
        f"errors {'_and_'.join(names) or 'no'}\nnorm fully_normalized\n"
        f"tide_system {tide}\nend_of_head\n"
    )
    stream.write(header.encode("ascii"))
    for n in range(model.degree + 1):
        for m in range(n + 1):
            i = harmonic_index(n, m)
            values = [
                repr(float(value))
                for item in series
                for value in (item.cosine[i], item.sine[i])
            ]
            stream.write(f"gfc {n} {m} {' '.join(values)}\n".encode("ascii"))
