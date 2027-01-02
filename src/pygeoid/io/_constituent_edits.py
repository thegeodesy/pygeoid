"""Construct explicitly edited constituent tokens for canonical tide exchange."""

from collections.abc import Mapping
from typing import NamedTuple

from ._amplitude_phase import _amplitude_phase
from ._constituent_output import _encode_ocean_tides
from ._constituent_pairs import _constituent_pairs
from ._tide_header import _tide_header
from ._tide_roundtrip import _DigestSink, _tokens


class _EditedConstituents(NamedTuple):
    declarations: tuple
    records: tuple


def _constituent_edits(declarations, records, edits):
    """Prepare an independently validated copy of supplied tide record tokens.

    Parameters
    ----------
    declarations, records : iterable of token sequences
        Complete original inputs to the canonical tide writer, including
        optional header declarations and Love numbers if present.
    edits : mapping or iterable of pairs
        Original constituent identity (keyword, degree, order, direction,
        doodson) and mapping of named fields to replacement string
        tokens. Degree and order in the identity are integers, Doodson
        identifiers are exact signed strings. Editable fields are 'degree',
        'order', 'direction', 'doodson', and either 'C', 'S' or 'A', 'P'
        according to the original family. Uncertainty fields and Love
        numbers are not editable here.

    Returns
    -------
    _EditedConstituents
        Immutable header and record token tuples in input order. Pass
        these to the canonical writer with its explicit order policy.

    Raises
    ------
    ValueError
        For an unknown or repeated edit identity, invalid field or token,
        non-representable source, or collision in the final identities.

    Notes
    -----
    Edits are simultaneous and keyed against the original records, not
    physical row positions. Identity swaps are permitted when the final
    keys remain distinct. All six tide record families have distinct identities.
    Unchanged tokens, including signed Doodson labels, directions, zero
    amplitudes, inactive phase, zonal quadratures, uncertainties and
    physical declarations, are copied without conversion or rounding.
    Replacement values are in the original source units and convention.
    C/S values may be signed; A/P amplitudes must be nonnegative as in
    the existing reader. No phase wrapping, CS/AP conversion, byte-level
    replay or uncertainty inference is performed. Unrepresentable opaque
    metadata is refused rather than lost. Inputs are not mutated.

    Examples
    --------
    >>> from io import BytesIO
    >>> header = [s.split() for s in ("product_type ocean_tides", "modelname T",
    ...     "earth_gravity_constant 4e14", "radius 6e6", "max_degree 2",
    ...     "errors no")]
    >>> rows = ["ocs 2 1 retro -001.234 1 0".split()]
    >>> copy = _constituent_edits(header, rows, {
    ...     ("ocs", 2, 1, "retro", "-001.234"): {"C": "-2"}})
    >>> copy.records
    (('ocs', '2', '1', 'retro', '-001.234', '-2', '0'),)
    >>> stream = BytesIO()
    >>> _encode_ocean_tides(*copy, stream, order="canonical")
    >>> stream.getvalue().splitlines()[-1]
    b'ocs 2 1 retro -001.234 -2 0'
    """
    header, body = tuple(_tokens(declarations)), tuple(_tokens(records))
    # The writer's full preflight rejects ambiguous or lossy inputs even
    # when a subsequent edit would otherwise mask their original defect.
    _encode_ocean_tides(header, body, _DigestSink(), order="input")
    info = _tide_header(header, [row for row in body if row[0] == "lovnr"])
    options = dict(errors=info["errors"], max_degree=info["degree"])
    cs = _constituent_pairs(
        [(i, row) for i, row in enumerate(body) if row[0].endswith("cs")], **options
    )
    ap = _amplitude_phase(
        [(i, row) for i, row in enumerate(body) if row[0].endswith("ap")], **options
    )
    original = cs | ap
    result = list(body)
    seen = set()
    for key, fields in edits.items() if isinstance(edits, Mapping) else edits:
        if (
            not isinstance(key, tuple)
            or len(key) != 5
            or not all(isinstance(key[i], str) for i in (0, 3, 4))
            or type(key[1]) is not int
            or type(key[2]) is not int
            or key not in original
            or key in seen
        ):
            raise ValueError("Unknown or repeated original constituent identity")
        seen.add(key)
        names = ("degree", "order", "direction", "doodson")
        names += ("C", "S") if key[0].endswith("cs") else ("A", "P")
        if not isinstance(fields, Mapping) or not fields.keys() <= set(names):
            raise ValueError("Invalid editable constituent field")
        row = original[key]
        raw = list(row["raw"])
        for name, token in fields.items():
            raw[1 + names.index(name)] = token
        result[row["location"]] = tuple(raw)
    # Validate the entire final set, not transient intermediate identities.
    _encode_ocean_tides(header, result, _DigestSink(), order="input")
    return _EditedConstituents(header, tuple(result))
