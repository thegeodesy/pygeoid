"""Read a static file by content on exactly one selected snapshot."""

from array import array
from inspect import signature
from pathlib import Path

from thegeodesy import u
from thegeodesy.numerics import Harmonics

from pygeoid.models import GravityModel, ModelSource

from ._coefficient_offsets import _line_offsets
from ._coefficient_probe import _HeaderReader, _resolve_coefficient_format
from ._coefficient_stream import _CONTENT_LIMIT, _SOURCE_LIMIT, _coefficient_stream
from ._decimal_coefficients import _decimal_coefficient
from ._icgem import _ERRORS, _decode_snapshot, _header, _lines
from ._record_index import _RecordIndex
from ._unnormalised_source import _unnormalised_source

_INDEX_LIMIT = 32 * 1024**2
_PROBE_LIMIT = 1024**2


def _unnormalised_model(stream, path, source, content, selected, frame, header):
    if (
        not hasattr(Harmonics, "from_packed")
        or "exponents" not in signature(Harmonics.from_packed).parameters
    ):
        raise NotImplementedError("Scaled packed conversion requires thegeodesy 0.0.22")
    offsets = array("Q", [0])
    for _, _, hi in _line_offsets(stream, line_limit=65536):
        if (len(offsets) + 1) * offsets.itemsize > _INDEX_LIMIT:
            raise ValueError("Record index budget exceeded")
        offsets.append(hi)
    index = _RecordIndex(stream, offsets, source, content, selected)
    # ICGEM real geodetic harmonics exclude the Condon–Shortley phase.
    coefficients, errors, records, identity, _ = _unnormalised_source(
        index, csphase=False
    )
    tide = header.get("tide_system", "unknown")
    notes = [
        f"Maximum degree {header['max_degree']}",
        "Unnormalised (declared); converted to fully normalised, phase-free",
        f"Tide system {tide}",
        f"Errors {header['errors']}",
    ]
    for _, row in records:
        if int(row[2]) == 0:
            for i, name in enumerate(_ERRORS[header["errors"]], 1):
                token = row[4 + 2 * i]
                if _decimal_coefficient(token, error=True).mantissa > 0:
                    notes.append(f"Inactive {name} sigma S({int(row[1])},0) = {token}")
    digest, content_digest, member = identity
    if member is not None:
        notes.append(f"Selected content SHA-256 {content_digest}")
    return GravityModel(
        name=header["modelname"],
        body="Earth",
        frame=frame,
        gm=header["earth_gravity_constant"] * u.m**3 / u.s**2,
        radius=header["radius"] * u.m,
        tide_system=None if tide == "unknown" else tide.replace("_", "-"),
        coefficients=coefficients,
        errors=errors,
        source=ModelSource(path.name, digest, member, tuple(notes)),
    )


def _model_input(path, *, format, member, frame, zero_degrees):
    path = Path(path)
    with _coefficient_stream(
        path,
        member=member,
        source_limit=_SOURCE_LIMIT,
        content_limit=_CONTENT_LIMIT,
        auto_member=True,
    ) as (stream, source, content, selected):
        return _decode_model_snapshot(
            stream, path, source, content, selected, frame, zero_degrees, format=format
        )


def _decode_model_snapshot(
    stream, path, source, content, selected, frame, zero_degrees, *, format=None
):
    """Apply the class loading profile to one already verified snapshot."""
    if format is not None and (
        not isinstance(format, str) or format.lower() != "icgem"
    ):
        raise ValueError("Unsupported coefficient format hint")
    try:
        _resolve_coefficient_format(stream, byte_limit=_PROBE_LIMIT, format_hint=format)
    except ValueError as strict_error:
        try:
            header = _header(
                _lines(_HeaderReader(stream, _PROBE_LIMIT)), unnormalised=True
            )
        except ValueError:
            raise strict_error from None
        finally:
            stream.seek(0)
        if tuple(zero_degrees):
            raise ValueError("Unnormalised models require complete support")
        return _unnormalised_model(
            stream, path, source, content, selected, frame, header
        )
    return _decode_snapshot(
        stream, path, source, content, selected, frame, zero_degrees
    )
