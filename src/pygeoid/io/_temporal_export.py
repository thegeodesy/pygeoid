"""Loss-aware single-file export of retained temporal parameter records."""

import re
from array import array
from datetime import datetime, time
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from pygeoid.models._temporal_factors import _civil_elapsed, _temporal_sum
from pygeoid.models._temporal_model import TemporalGravityModel

from ._coefficient_offsets import _line_offsets
from ._coefficient_stream import _CONTENT_LIMIT, _SOURCE_LIMIT
from ._icgem import _ERRORS
from ._model_output import _write_model_output
from ._record_index import _record_index, _RecordIndex
from ._temporal_input import _temporal_input
from ._temporal_output import _encode_temporal_gfc
from ._temporal_roundtrip import _temporal_roundtrip
from ._temporal_source import _temporal_source

_CONVENTION = "gregorian-julian-year"
_LIMITS = dict(
    source_limit=_SOURCE_LIMIT,
    content_limit=_CONTENT_LIMIT,
    line_limit=65536,
    index_limit=32 * 1024**2,
)
_DECLARATION = re.compile(
    r"Format icgem2\.0|Maximum degree [0-9]+|"
    r"Fully normalised \((?:declared|ICGEM default)\); phase-free|"
    r"Tide system (?:unknown|tide_free|zero_tide|mean_tide)|"
    r"Selected content SHA-256 [0-9a-f]{64}|"
    r"Year convention gregorian-julian-year; half-open validity"
)


def _retained_records(model, records, errors):
    rows = {}
    layouts = []
    for note in model.source.notes:
        match = re.fullmatch(r"line ([1-9][0-9]*): (.+)", note)
        if match:
            ordinal = int(match[1])
            if ordinal in rows:
                raise ValueError("Duplicate retained record identity")
            rows[ordinal] = tuple(match[2].split())
        elif note.startswith("Errors "):
            layouts.append(note[7:])
        elif not _DECLARATION.fullmatch(note):
            raise ValueError(f"Unrepresentable temporal source note: {note}")
    if len(layouts) > 1 or (layouts and errors is not None and errors != layouts[0]):
        raise ValueError("Conflicting retained error declaration")
    errors = layouts[0] if layouts else errors
    if errors not in _ERRORS:
        raise ValueError("Explicit retained error layout required")
    retained = tuple(rows[key] for key in sorted(rows))
    if records is not None:
        records = tuple(tuple(row) for row in records)
        if retained and retained != records:
            raise ValueError("Supplied records differ from retained source parameters")
    else:
        records = retained
    if not records:
        raise ValueError("Explicit retained temporal records required")
    return records, errors


def _entry_signature(model):
    """Compare parameter identities apart from source-local line labels."""
    return tuple(
        tuple(
            sorted(
                (lo, hi, base[1], tuple(sorted(term[1] for term in terms)))
                for lo, hi, base, terms in windows
            )
        )
        for windows in model.entries
    )


def _reference_index(header, records):
    """Construct an independent tab-separated snapshot from explicit lexemes."""
    raw = (
        "".join(f"{key}\t{value}\n" for key, value in header.items())
        + "end_of_head\n"
        + "".join("\t".join(row) + "\n" for row in records)
    ).encode("ascii")
    if len(raw) > min(_CONTENT_LIMIT, _SOURCE_LIMIT):
        raise ValueError("Temporal snapshot budget exceeded")
    stream = BytesIO(raw)
    offsets = array("Q", [0])
    for _, _, hi in _line_offsets(stream, line_limit=_LIMITS["line_limit"]):
        if (len(offsets) + 1) * offsets.itemsize > _LIMITS["index_limit"]:
            raise ValueError("Temporal record index budget exceeded")
        offsets.append(hi)
    digest = sha256(raw).hexdigest()
    return _RecordIndex(stream, offsets, digest, digest, None)


def _legacy_evidence(index, epochs, *, convention):
    header, static, temporal, opaque = _temporal_source(index)
    if opaque:
        raise ValueError("Unexpected opaque temporal records")
    rows = [(ordinal, raw) for ordinal, raw, _ in static.values()]
    rows.extend(
        (term["location"], term["raw"])
        for group in temporal.values()
        for term in group.values()
    )
    snapshots = []
    for epoch in epochs:
        sample = [(ident, entry[2][:2]) for ident, entry in static.items()]
        for ident, group in temporal.items():
            base = group["gfct", None]
            origin = datetime.combine(base["date"].civil, time())
            elapsed = float(_civil_elapsed(epoch, origin, convention=convention))
            kinds = {"trnd": "linear", "asin": "sine", "acos": "cosine"}
            terms = [
                (kinds[kind], (term["C"], term["S"]), 0, period)
                for (kind, period), term in group.items()
                if kind != "gfct"
            ]
            value, _ = _temporal_sum((base["C"], base["S"]), terms, year=elapsed)
            sample.append((ident, tuple(value)))
        snapshots.append(tuple(sorted(sample)))
    return header, tuple(raw for _, raw in sorted(rows)), tuple(snapshots)


def _write_temporal_records(
    path,
    *,
    header,
    records,
    epochs,
    convention,
    legacy_origin=None,
    format=None,
    member=None,
    overwrite=False,
    model=None,
):
    """Write retained version-one or version-two records and verify reopening.

    Version one has no declared validity end. Probe dates use an explicitly
    requested midnight interpretation of its day-only origin, not a model
    validity or physical time-scale inference. Version two uses half-open
    windows. All amplitudes, sigmas, date and period lexemes are preserved.
    A caller-supplied complete model is checked against every parameter,
    not merely the epoch probes. Publication follows successful checking.
    """
    path = Path(path)
    if member is not None:
        raise ValueError("Temporal export requires a single plain file")
    epochs = tuple(epochs)
    if not epochs or convention != _CONVENTION:
        raise ValueError("Explicit civil epoch probes required")
    for epoch in epochs:
        _civil_elapsed(epoch, epoch, convention=convention)
    records = tuple(tuple(row) for row in records)
    header = dict(header)
    legacy = header.get("format") == "icgem1.0"
    if (legacy and legacy_origin != "midnight") or (
        not legacy and legacy_origin is not None
    ):
        raise ValueError("Explicit legacy midnight origin required only for ICGEM 1.0")
    if legacy and model is not None:
        raise ValueError("Legacy export cannot retain bounded model validity")

    def produce(stream):
        _encode_temporal_gfc(header, records, stream)
        stream.flush()
        original = _reference_index(header, records)
        with _record_index(stream.name, **_LIMITS) as exported:
            if legacy:
                if _legacy_evidence(
                    original, epochs, convention=convention
                ) != _legacy_evidence(exported, epochs, convention=convention):
                    raise ValueError("Legacy temporal records or epoch probes changed")
            else:
                _temporal_roundtrip(
                    original,
                    exported,
                    epochs=epochs,
                    convention=convention,
                    endpoint="half-open",
                )
            if model is not None:
                reopened = _temporal_input(
                    exported, source_name=path.name, convention=convention
                )
                if _entry_signature(model) != _entry_signature(reopened):
                    raise ValueError("Retained temporal parameters do not match model")
                for epoch in epochs:
                    before = model.at_epoch(epoch, convention=convention).coefficients
                    after = reopened.at_epoch(epoch, convention=convention).coefficients
                    if not (
                        (before.cosine == after.cosine).all()
                        and (before.sine == after.sine).all()
                    ):
                        raise ValueError("Temporal model epoch changed")

    return _write_model_output(
        path, produce, format=format, member=None, replace=overwrite
    )


def _export_temporal_model(
    model, path, *, version, errors, records, epochs, format, member, overwrite
):
    if not isinstance(model, TemporalGravityModel):
        raise TypeError("Expected temporal gravity model")
    if version != "icgem2.0":
        raise ValueError("Only ICGEM 2.0 retains bounded temporal model validity")
    if (
        model.body != "Earth"
        or model.frame is not None
        or model.convention != _CONVENTION
    ):
        raise ValueError("Unrepresentable temporal model convention or frame")
    records, errors = _retained_records(model, records, errors)
    header = dict(
        modelname=model.name,
        product_type="gravity_field",
        earth_gravity_constant=repr(float(model.gm.magnitude)),
        radius=repr(float(model.radius.magnitude)),
        max_degree=str(model.degree),
        errors=errors,
        norm="fully_normalized",
        tide_system=model.tide_system.replace("-", "_")
        if model.tide_system
        else "unknown",
        format=version,
    )
    return _write_temporal_records(
        path,
        header=header,
        records=records,
        epochs=epochs,
        convention=model.convention,
        model=model,
        format=format,
        member=member,
        overwrite=overwrite,
    )
