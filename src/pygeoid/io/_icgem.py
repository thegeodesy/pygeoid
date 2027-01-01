"""Local static Earth gravity fields in the ICGEM coefficient format."""

import re
from dataclasses import replace
from math import isfinite
from numbers import Integral
from pathlib import Path

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel, ModelSource

from ._coefficient_presence import _validate_presence
from ._coefficient_stream import (
    _CONTENT_LIMIT,
    _METADATA_LIMIT,
    _SOURCE_LIMIT,
    _coefficient_stream,
)

_REQUIRED = {
    "modelname",
    "earth_gravity_constant",
    "radius",
    "max_degree",
    "product_type",
    "errors",
}
_KEYS = _REQUIRED | {"norm", "tide_system", "format"}
_TIME = {"gfct", "trnd", "dot", "asin", "acos"}
_ERRORS = {
    "no": (),
    "formal": ("formal",),
    "calibrated": ("calibrated",),
    "calibrated_and_formal": ("calibrated", "formal"),
}


_RECORDS = _KEYS | _TIME | {"gfc", "gravity_constant", "begin_of_head", "end_of_head"}


def _number(text):
    if "_" in text:
        raise ValueError("Invalid floating-point number")
    token = text.replace("d", "e").replace("D", "e")
    value = float(token)
    if value == 0 and any(d in "123456789" for d in token.lower().split("e")[0]):
        raise ValueError("ICGEM value underflows binary64")
    if not isfinite(value):
        raise ValueError("Non-finite ICGEM value")
    return value


def _integer(text):
    if not text.isascii() or not text.isdecimal():
        raise ValueError("Invalid degree or order")
    return int(text)


def _lines(stream):
    line_number = 0
    while line := stream.readline(65537):
        line_number += 1
        if len(line) > 65536:
            raise ValueError(f"Line {line_number}: Excessive ICGEM line length")
        # Some historical free-text citations use non-UTF-8 characters.
        text = line.decode("latin-1")
        parts = text.split()
        if parts:
            yield line_number, parts, text


def _location(number, text, index):
    """Locate a token on the diagnostic path only. Latin-1 preserves bytes."""
    for i, match in enumerate(re.finditer(r"\S+", text)):
        if i == index:
            return f"Line {number}, token {index + 1}, column {match.start() + 1}"
    return f"Line {number}, missing token {index + 1}"


def _header(lines, *, unnormalised=False):
    header = {}
    positions = {}
    invalid = None
    for line_number, parts, text in lines:
        key = parts[0]
        if key == "begin_of_head":
            header.clear()
            positions.clear()
            invalid = None
        elif key == "end_of_head":
            break
        elif key.lower() in _RECORDS:
            if key not in _KEYS or key in header or len(parts) < 2:
                if invalid is None:
                    index = 1 if key in _KEYS and len(parts) < 2 else 0
                    invalid = (
                        f"{_location(line_number, text, index)}: "
                        f"Invalid or duplicate ICGEM header entry {key}"
                    )
            else:
                header[key] = parts[1]
                positions[key] = _location(line_number, text, 1)
    else:
        raise ValueError("Missing end_of_head")
    if invalid is not None:
        raise ValueError(invalid)
    if missing := sorted(_REQUIRED - header.keys()):
        raise ValueError(f"Missing ICGEM declarations {missing}")

    def error(field, message):
        return ValueError(f"{positions[field]}: {message}")

    if header["product_type"] != "gravity_field":
        raise error("product_type", "Expected a gravity_field product")
    if header.get("format", "icgem1.0") not in {"icgem1.0", "icgem2.0"}:
        raise error("format", "Unsupported ICGEM format")
    if unnormalised:
        if header.get("norm") != "unnormalized":
            raise ValueError("Require an explicit unnormalised declaration")
    elif header.get("norm", "fully_normalized") != "fully_normalized":
        raise error("norm", "Require fully normalised coefficients")
    if header.get("tide_system", "unknown") not in {
        "unknown",
        "zero_tide",
        "tide_free",
        "mean_tide",
    }:
        raise error("tide_system", "Unknown ICGEM tide declaration")
    if header["errors"] not in _ERRORS:
        raise error("errors", "Unknown ICGEM errors declaration")

    for key in ("max_degree", "radius", "earth_gravity_constant"):
        try:
            header[key] = (
                _integer(header[key]) if key == "max_degree" else _number(header[key])
            )
        except ValueError as exc:
            raise error(key, str(exc)) from exc
        if key != "max_degree" and header[key] <= 0:
            raise error(key, f"Expected positive {key}")
    if header["max_degree"] > 2190:
        raise error("max_degree", "Maximum supported ICGEM degree is 2190")
    return header


def _scan_rows(lines, degree, excluded, width, seen, degree_starts):
    """Validate each static record and locate malformed tokens on demand."""
    for line_number, row, text in lines:
        key = row[0]
        if key in _TIME:
            raise ValueError(
                f"{_location(line_number, text, 0)}: "
                f"Time-variable ICGEM terms require an epoch model"
            )
        if key != "gfc" and key.lower() in _RECORDS:
            raise ValueError(
                f"{_location(line_number, text, 0)}: "
                f"Repeated ICGEM header in coefficient data"
            )
        if key != "gfc":
            continue
        if len(row) < 3 + width:
            raise ValueError(
                f"Line {line_number}, missing token {len(row) + 1}: "
                "Incomplete gfc record"
            )

        try:
            i = 1
            n = _integer(row[i])
            i = 2
            m = _integer(row[i])
        except ValueError as exc:
            raise ValueError(f"{_location(line_number, text, i)}: {exc}") from exc
        if m > n or n > degree or n in excluded:
            raise ValueError(
                f"Line {line_number}, tokens 2–3: "
                f"Invalid or excluded ICGEM term ({n}, {m})"
            )
        index = degree_starts[n] + m
        if seen[index]:
            raise ValueError(
                f"Line {line_number}, tokens 2–3: Duplicate coefficient ({n}, {m})"
            )
        values = []
        try:
            for token in row[3 : 3 + width]:
                values.append(_number(token))
        except ValueError as exc:
            location = _location(line_number, text, 3 + len(values))
            raise ValueError(f"{location}: {exc}") from exc
        if m == 0 and values[1] != 0:
            raise ValueError(
                f"{_location(line_number, text, 4)}: "
                "Order-zero sine coefficients must vanish"
            )
        for j, value in enumerate(values[2:], 5):
            if value < 0:
                raise ValueError(
                    f"{_location(line_number, text, j)}: "
                    "Negative coefficient standard error"
                )
        seen[index] = True
        yield n, m, index, values, row


def _decode(stream, path, digest, member, frame, zero_degrees):
    lines = _lines(stream)
    h = _header(lines)
    degree = h["max_degree"]
    excluded = tuple(zero_degrees)
    if any(
        isinstance(k, (bool, np.bool_))
        or np.ma.is_masked(k)
        or not isinstance(k, Integral)
        or not 1 <= k <= degree
        for k in excluded
    ) or len(set(excluded)) != len(excluded):
        raise ValueError("Expected distinct omitted positive degrees within the model")
    excluded = set(map(int, excluded))
    names = _ERRORS[h["errors"]]
    width = 2 * (len(names) + 1)
    size = harmonic_size(degree)
    degree_starts = [harmonic_index(n, 0) for n in range(degree + 1)]
    data = np.zeros((width, size))
    seen = np.zeros(size, dtype=bool)

    unused = []
    for n, m, index, values, row in _scan_rows(
        lines, degree, excluded, width, seen, degree_starts
    ):
        data[:, index] = values
        if m == 0:
            for i, name in enumerate(names, 1):
                # S(n,0) multiplies sin(0). Some published tables still
                # supply a positive standard error for this inactive slot.
                sigma = data[2 * i + 1, index]
                if sigma > 0:
                    unused.append(f"Inactive {name} sigma S({n},0) = {row[4 + 2 * i]}")
                    data[2 * i + 1, index] = 0
    try:
        excluded = _validate_presence(seen, degree, zero_degrees=excluded)
    except ValueError as exc:
        raise ValueError("Incomplete ICGEM coefficient triangle") from exc

    tide = h.get("tide_system", "unknown")
    normalisation = "declared" if "norm" in h else "ICGEM default"
    source = ModelSource(
        path.name,
        digest,
        member,
        (
            f"Maximum degree {degree}",
            f"Fully normalised ({normalisation})",
            f"Tide system {tide}",
            f"Errors {h['errors']}",
            *unused,
            *(
                f"Degree {n} omitted and set to zero by request"
                for n in sorted(excluded)
            ),
        ),
    )
    errors = {
        name: Harmonics(data[2 * i], data[2 * i + 1]) for i, name in enumerate(names, 1)
    }
    return GravityModel(
        name=h["modelname"],
        body="Earth",
        frame=frame,
        gm=h["earth_gravity_constant"] * u.m**3 / u.s**2,
        radius=h["radius"] * u.m,
        tide_system=None if tide == "unknown" else tide.replace("_", "-"),
        coefficients=Harmonics(*data[:2]),
        errors=errors,
        source=source,
    )


def _decode_snapshot(
    stream, path, digest, content_digest, selected_member, frame, zero_degrees
):
    """Attach the selected content identity to a decoded archive member."""
    model = _decode(stream, path, digest, selected_member, frame, zero_degrees)
    if selected_member is None:
        return model
    source = replace(
        model.source,
        notes=(*model.source.notes, f"Selected content SHA-256 {content_digest}"),
    )
    return replace(model, source=source)


def read_icgem(path, *, member=None, frame=None, zero_degrees=()):
    """Decode a static ICGEM Earth model from local bytes.

    Parameters
    ----------
    path : path-like
        A local .gfc file or ZIP archive. No retrieval is performed.
    member : str, optional
        Exact unique ZIP member name. Required for archives. The member
        is decoded from a verified temporary snapshot, without extracting
        archive paths.
    frame : str, optional
        Body-fixed realisation supplied by the caller. The format does
        not establish the frame.
    zero_degrees : iterable of int, optional
        Entirely absent positive degrees to represent by zero, for
        example (1,) in a geocentric model that omits degree one.
        Default to requiring every coefficient. Always require C00.

    Returns
    -------
    pygeoid.models.GravityModel
        Fully normalised coefficients, declared formal or calibrated
        errors, GM in m³/s², radius in metres and source-file digest.
        ZIP sources also record the selected content SHA-256 in their notes.
        An unknown tide system remains None. Any requested zero fill
        is recorded in the source notes, including the corresponding
        error slots, for which no standard errors were reported.
        Reported errors for inactive order-zero sine terms are preserved
        in the notes and excluded from the numerical basis.

    Raises
    ------
    ValueError
        For incomplete, duplicate, time-dependent or unsupported terms,
        degrees above 2190, invalid metadata or ambiguous member selection.

    Notes
    -----
    Follow the static Earth field records in the 2023 ICGEM format,
    https://icgem.gfz.de/docs/ICGEM-Format-2023.pdf, pp. 1-4.
    Source and selected content are each limited to 2 GiB, enough for
    2,401,336 terms at several hundred bytes per record. ZIP metadata
    reads are limited to 8 MiB; exceptionally verbose files can exceed
    the budget. Temporary snapshots are closed after decoding.
    Omitted normalisation means fully normalised. No phase, permanent
    tide or reference-system conversion is applied.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io import read_icgem
    >>> lines = ["modelname Small", "product_type gravity_field",
    ...          "earth_gravity_constant 3.986e14", "radius 6378137",
    ...          "max_degree 0", "errors no", "end_of_head", "gfc 0 0 1 0"]
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "small.gfc"
    ...     _ = path.write_text(chr(10).join(lines))
    ...     model = read_icgem(path)
    >>> model.coefficients.cosine.tolist()
    [1.0]
    """
    path = Path(path)
    with _coefficient_stream(
        path,
        member=member,
        source_limit=_SOURCE_LIMIT,
        content_limit=_CONTENT_LIMIT,
        metadata_limit=_METADATA_LIMIT,
    ) as (stream, digest, content_digest, selected_member):
        return _decode_snapshot(
            stream, path, digest, content_digest, selected_member, frame, zero_degrees
        )
