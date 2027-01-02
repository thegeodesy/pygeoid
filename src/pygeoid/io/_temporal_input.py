"""Construct a temporal model from one verified ICGEM 2.0 snapshot."""

from thegeodesy import u
from thegeodesy.numerics import harmonic_size

from pygeoid.models._model import ModelSource
from pygeoid.models._temporal_model import TemporalGravityModel

from ._icgem import _ERRORS, _KEYS, _header
from ._record_index import _RecordIndex
from ._temporal_source import _temporal_source

_KINDS = {"trnd": "linear", "asin": "sine", "acos": "cosine"}


def _indexed_lines(index):
    for ordinal in range(len(index)):
        text = index.line(ordinal).raw.decode("latin-1")
        if parts := text.split():
            yield ordinal + 1, parts, text


def _temporal_input(index, *, source_name, convention, frame=None):
    """Construct a nominal temporal Earth model without filling missing terms.

    Parameters
    ----------
    index : _RecordIndex
        Open verified index of an explicit ICGEM 2.0 gravity field with
        complete packed support. The default ICGEM normalisation applies
        if not declared.
    source_name : str
        Original file name, including the container name for archives.
    convention : {'gregorian-julian-year'}
        Explicit naive Gregorian civil instants and 365.25 civil days per
        elapsed year. Validity windows include the start, exclude the end,
        and each temporal term uses its own interval start as origin.
    frame : str, optional
        Caller-supplied body-fixed frame.

    Returns
    -------
    TemporalGravityModel
        Fully normalised, phase-free amplitudes, with source and selected
        content digests. Parameter labels identify one-based source lines.
        The source notes retain each labelled record's required lexemes,
        including separate calibrated and formal standard errors (also
        inactive zonal sine errors). Errors are not propagated to epochs.

    Raises
    ------
    ValueError
        For unsupported conventions, incomplete support or invalid data.
        Version 1.0 validity is not inferred.

    Examples
    --------
    >>> from datetime import datetime
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io._record_index import _record_index
    >>> lines = ["format icgem2.0", "modelname Synthetic",
    ...     "product_type gravity_field", "earth_gravity_constant 4e14",
    ...     "radius 6e6", "max_degree 0", "errors no", "end_of_head",
    ...     "gfct 0 0 2 0 20240101.0000 20240201.0000"]
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "small.gfc"
    ...     _ = path.write_text(chr(10).join(lines))
    ...     with _record_index(path, source_limit=1000, content_limit=1000,
    ...                        line_limit=100, index_limit=1000) as index:
    ...         model = _temporal_input(index, source_name=path.name,
    ...             convention="gregorian-julian-year")
    >>> model.at_epoch(datetime(2024, 1, 1),
    ...     convention=model.convention).coefficients.cosine.tolist()
    [2.0]
    """
    if not isinstance(index, _RecordIndex):
        raise TypeError("Expected verified record index")
    if convention != "gregorian-julian-year":
        raise ValueError("Require explicit supported year convention")
    header = _header(_indexed_lines(index))
    if header.get("format") != "icgem2.0":
        raise ValueError("Require explicit ICGEM 2.0 validity")
    raw_header, static, temporal, _ = _temporal_source(index)
    if any(key.decode("latin-1") not in _KEYS for key in raw_header):
        raise ValueError("Unsupported ICGEM declaration")
    degree = header["max_degree"]
    if len(static) + len(temporal) != harmonic_size(degree):
        raise ValueError("Incomplete ICGEM coefficient triangle")

    errors = header["errors"]
    width = 5 + 2 * len(_ERRORS[errors])
    tide = header.get("tide_system", "unknown")
    normalisation = "declared" if "norm" in header else "ICGEM default"
    notes = [
        "Format icgem2.0",
        f"Maximum degree {degree}",
        f"Fully normalised ({normalisation}); phase-free",
        f"Tide system {tide}",
        f"Errors {errors}",
        f"Selected content SHA-256 {index.content_digest}",
        f"Year convention {convention}; half-open validity",
    ]

    def label(ordinal, raw, tail):
        ident = f"line {ordinal + 1}"
        notes.append(f"{ident}: {' '.join(raw[: width + tail])}")
        return ident

    entries = []
    for n in range(degree + 1):
        for m in range(n + 1):
            key = (n, m)
            if key in static:
                ordinal, raw, values = static[key]
                entries.append(
                    ((None, None, (label(ordinal, raw, 0), values[:2]), ()),)
                )
                continue
            windows = []
            for _, terms in temporal[key]:
                base = terms["gfct", None]
                lo, hi = (date.civil for date in base["window"])
                base_id = label(base["location"], base["raw"], 2)
                contributions = []
                for (kind, period), term in terms.items():
                    if kind == "gfct":
                        continue
                    term_id = label(
                        term["location"], term["raw"], 2 + (period is not None)
                    )
                    contributions.append(
                        (
                            term_id,
                            (
                                _KINDS[kind],
                                term["values"][:2],
                                term["origin"].civil,
                                period,
                            ),
                        )
                    )
                windows.append((lo, hi, (base_id, base["values"][:2]), contributions))
            entries.append(windows)
    return TemporalGravityModel(
        degree=degree,
        entries=entries,
        convention=convention,
        name=header["modelname"],
        body="Earth",
        frame=frame,
        gm=header["earth_gravity_constant"] * u.m**3 / u.s**2,
        radius=header["radius"] * u.m,
        tide_system=None if tide == "unknown" else tide.replace("_", "-"),
        source=ModelSource(
            source_name, index.source_digest, index.member, tuple(notes)
        ),
    )
