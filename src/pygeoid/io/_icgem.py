"""Local static Earth gravity fields in the ICGEM coefficient format."""

from hashlib import file_digest
from math import isfinite
from numbers import Integral
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

from pygeoid.models import GravityModel, ModelSource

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
    while line := stream.readline(65537):
        if len(line) > 65536:
            raise ValueError("Excessive ICGEM line length")
        # Some historical free-text citations use non-UTF-8 characters.
        parts = line.decode("latin-1").split()
        if parts:
            yield parts


def _header(lines):
    pairs = []
    for parts in lines:
        if parts[0] == "begin_of_head":
            pairs.clear()
        elif parts[0] == "end_of_head":
            break
        elif parts[0].lower() in _RECORDS:
            pairs.append(parts)
    else:
        raise ValueError("Missing end_of_head")

    header = {}
    for parts in pairs:
        key = parts[0]
        if key not in _KEYS or key in header or len(parts) < 2:
            raise ValueError(f"Invalid or duplicate ICGEM header entry {key}")
        header[key] = parts[1]
    if missing := sorted(_REQUIRED - header.keys()):
        raise ValueError(f"Missing ICGEM declarations {missing}")
    if header["product_type"] != "gravity_field":
        raise ValueError("Expected a gravity_field product")
    if header.get("format", "icgem1.0") not in {"icgem1.0", "icgem2.0"}:
        raise ValueError("Unsupported ICGEM format")
    if header.get("norm", "fully_normalized") != "fully_normalized":
        raise ValueError("Require fully normalised coefficients")
    if header.get("tide_system", "unknown") not in {
        "unknown",
        "zero_tide",
        "tide_free",
        "mean_tide",
    }:
        raise ValueError("Unknown ICGEM tide declaration")
    if header["errors"] not in _ERRORS:
        raise ValueError("Unknown ICGEM errors declaration")
    return header


def _decode(stream, path, digest, member, frame, zero_degrees):
    lines = _lines(stream)
    h = _header(lines)
    degree = _integer(h["max_degree"])
    if degree > 2190:
        raise ValueError("Maximum supported ICGEM degree is 2190")
    excluded = tuple(zero_degrees)
    if any(
        isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= degree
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
    for k in excluded:
        seen[degree_starts[k] : harmonic_size(k)] = True

    unused = []
    for row in lines:
        key = row[0]
        if key in _TIME:
            raise ValueError("Time-variable ICGEM terms require an epoch model")
        if key != "gfc" and key.lower() in _RECORDS:
            raise ValueError("Repeated ICGEM header in coefficient data")
        if key != "gfc":
            continue
        if len(row) < 3 + width:
            raise ValueError("Incomplete gfc record")
        n, m = _integer(row[1]), _integer(row[2])
        if m > n or n > degree or n in excluded:
            raise ValueError(f"Invalid or excluded ICGEM term ({n}, {m})")
        index = degree_starts[n] + m
        if seen[index]:
            raise ValueError(f"Duplicate coefficient ({n}, {m})")
        data[:, index] = [_number(t) for t in row[3 : 3 + width]]
        if m == 0:
            for i, name in enumerate(names, 1):
                # S(n,0) multiplies sin(0). Some published tables still
                # supply a positive standard error for this inactive slot.
                sigma = data[2 * i + 1, index]
                if sigma > 0:
                    unused.append(f"Inactive {name} sigma S({n},0) = {row[4 + 2 * i]}")
                    data[2 * i + 1, index] = 0
        seen[index] = True
    if not seen.all():
        raise ValueError("Incomplete ICGEM coefficient triangle")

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
        gm=_number(h["earth_gravity_constant"]) * u.m**3 / u.s**2,
        radius=_number(h["radius"]) * u.m,
        tide_system=None if tide == "unknown" else tide.replace("_", "-"),
        coefficients=Harmonics(*data[:2]),
        errors=errors,
        source=source,
    )


def read_icgem(path, *, member=None, frame=None, zero_degrees=()):
    """Decode a static ICGEM Earth model from local bytes.

    Parameters
    ----------
    path : path-like
        A local .gfc file or ZIP archive. No retrieval is performed.
    member : str, optional
        Exact unique ZIP member name. Required for archives. The member
        is streamed directly without extracting it to the file system.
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
    with path.open("rb") as raw:
        digest = file_digest(raw, "sha256").hexdigest()
        raw.seek(0)
        archive = is_zipfile(raw)
        raw.seek(0)
        if not archive:
            if member is not None:
                raise ValueError("Member selection requires a ZIP archive")
            return _decode(raw, path, digest, None, frame, zero_degrees)
        with ZipFile(raw) as container:
            matches = [
                item
                for item in container.infolist()
                if item.filename == member and not item.is_dir()
            ]
            if len(matches) != 1:
                raise ValueError("Select one unique ICGEM ZIP member")
            with container.open(matches[0]) as stream:
                return _decode(stream, path, digest, member, frame, zero_degrees)
