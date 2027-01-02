"""Canonical static coefficient text, without file or archive policy."""

import re
from typing import NamedTuple

import numpy as np
from thegeodesy.numerics import harmonic_index

from pygeoid.models import GlobalGravityModel

from ._static_records import _encode_static_records

# The static reader records defaults and declarations in addition to the
# source identity. Other notes may carry evidence of incomplete support.
_DECLARATION = re.compile(
    r"Maximum degree [0-9]+|Fully normalised \(declared\)|"
    r"Fully normalised \(ICGEM default\)|"
    r"Unnormalised \(declared\); converted to fully normalised, phase-free|"
    r"Tide system (?:unknown|tide_free|zero_tide|mean_tide)|"
    r"Errors (?:no|formal|calibrated|calibrated_and_formal)|"
    r"Selected content SHA-256 [0-9a-f]{64}"
)


class _StaticClassification(NamedTuple):
    representable: tuple[str, ...]
    replaced_identity: tuple[str, ...]
    canonicalised_notes: tuple[str, ...]
    caller_frame: str | None
    blocking: tuple[tuple[str, str], ...]


def _classify_static_gfc(model):
    """Classify canonical output without emitting bytes or changing the model.

    Representable fields use the current model, not stale source header
    declarations. File identity is deliberately replaced, source declarations
    are canonicalised and caller frame is a separate unencoded metadata item.
    Blocking items are (category, detail) pairs; they cannot be waived by an
    omission policy. The public writers also refuse caller frame metadata.
    """
    if not isinstance(model, GlobalGravityModel):
        raise ValueError("Expected complete supported static Earth model")
    represented = ["gm", "radius", "normalisation"]
    blocking = []
    if model.body == "Earth":
        represented.append("body")
    else:
        blocking.append(("unsupported_convention", "Earth body required"))
    if model.first_degree == 0 and model.degree <= 2190:
        represented.append("degree")
    else:
        blocking.append(("omitted_support", "Complete degree-zero support required"))
    if (
        len("modelname ") + len(model.name) + 1 > 65536
        or not model.name.isascii()
        or not model.name.isprintable()
        or " " in model.name
    ):
        blocking.append(("model_name", "Unrepresentable model name"))
    else:
        represented.append("name")
    names = tuple(k for k in ("calibrated", "formal") if k in model.errors)
    series = (model.coefficients, *(model.errors[key] for key in names))
    for name, item in zip(("coefficients", *names), series, strict=True):
        if not np.isfinite(item.cosine).all() or not np.isfinite(item.sine).all():
            blocking.append(("nonfinite_coefficient", name))
        else:
            represented.append(name)
    tide = (
        "unknown" if model.tide_system is None else model.tide_system.replace("-", "_")
    )
    if tide not in ("unknown", "zero_tide", "tide_free", "mean_tide"):
        blocking.append(("unsupported_convention", "Unsupported tide system"))
    else:
        represented.append("tide_system")
    replaced = []
    declarations = []
    if model.source is not None:
        replaced.extend(("source.file", "source.sha256"))
        if model.source.member is not None:
            replaced.append("source.member")
        for note in model.source.notes:
            if _DECLARATION.fullmatch(note):
                if note.startswith("Selected content SHA-256 "):
                    replaced.append("source.content_sha256")
                else:
                    declarations.append(note)
            elif re.fullmatch(
                r"Degree [0-9]+ omitted and set to zero by request", note
            ):
                blocking.append(("omitted_support", note))
            elif re.fullmatch(
                r"Inactive (formal|calibrated) sigma S\([0-9]+,0\) = .+", note
            ):
                blocking.append(("inactive_sigma", note))
            else:
                blocking.append(("unknown_metadata", note))
    return _StaticClassification(
        tuple(represented),
        tuple(replaced),
        tuple(declarations),
        model.frame,
        tuple(blocking),
    )


def _encode_static_gfc(model, stream, *, metadata):
    """Write canonical ASCII GFC bytes for an explicitly complete model.

    metadata must be 'reject' or 'omit'; omission accepts loss of frame
    and source identity only. Source omissions/inactive sigmas are not
    representable and are rejected even under omission policy. Unknown
    source notes also require review before writing.
    """
    if metadata not in ("reject", "omit"):
        raise ValueError("Explicit metadata policy required")
    classification = _classify_static_gfc(model)
    if metadata == "reject" and (
        classification.caller_frame is not None or classification.replaced_identity
    ):
        raise ValueError("Unrepresentable metadata")
    if classification.blocking:
        raise ValueError(
            "Unrepresentable source notes or static field: "
            + "; ".join(
                f"{category}: {detail}" for category, detail in classification.blocking
            )
        )
    names = tuple(k for k in ("calibrated", "formal") if k in model.errors)
    series = (model.coefficients, *(model.errors[key] for key in names))
    tide = (
        "unknown" if model.tide_system is None else model.tide_system.replace("-", "_")
    )
    header = {
        "modelname": model.name,
        "product_type": "gravity_field",
        "earth_gravity_constant": repr(float(model.gm.magnitude)),
        "radius": repr(float(model.radius.magnitude)),
        "max_degree": str(model.degree),
        "errors": "_and_".join(names) or "no",
        "norm": "fully_normalized",
        "tide_system": tide,
    }

    def records():
        for n in range(model.degree + 1):
            for m in range(n + 1):
                i = harmonic_index(n, m)
                values = [
                    repr(float(value))
                    for item in series
                    for value in (item.cosine[i], item.sine[i])
                ]
                yield ("gfc", str(n), str(m), *values)

    _encode_static_records(header, records(), stream)
