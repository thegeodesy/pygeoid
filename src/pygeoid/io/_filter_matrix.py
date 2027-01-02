"""Read explicitly labelled local coefficient-space filter tables."""

import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from ._archive_manifest import _digest


class _FilterMatrix(NamedTuple):
    matrix: csr_matrix
    input_order: tuple
    output_order: tuple
    band: tuple[int, int]
    release: str
    source: str


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate filter table field")
        obj[key] = value
    return obj


def _key(value, band):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("Expected labelled harmonic key")
    k, n, m = value
    if (
        k not in ("C", "S")
        or type(n) is not int
        or type(m) is not int
        or not band[0] <= n <= band[1]
        or not 0 <= m <= n
        or (k == "S" and m == 0)
    ):
        raise ValueError("Invalid harmonic key or degree band")
    return k, n, m


def _order(values, band):
    if not isinstance(values, list) or not values:
        raise ValueError("Explicit input and output keys required")
    keys = tuple(_key(v, band) for v in values)
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate harmonic key")
    return tuple(sorted(keys, key=lambda k: (k[1], k[2], k[0])))


def _load_filter_matrix(path, *, digest, release):
    """Read a pinned local sparse weight table in the synthetic JSON format.

    Parameters
    ----------
    path : str or path-like
        Local UTF-8 JSON object with fields format, release, normalisation,
        band, input_keys, output_keys and entries. The format must be
        "labelled-sparse-v1", normalisation "fully_normalized", and band
        an inclusive pair of integer degrees. Keys are arrays [C or S,
        degree, order]; each entry is [output key, input key, weight].
        All omitted matrix entries are declared zero by this format;
        omitted coefficient labels are not implied to exist.
    digest : str
        Expected lowercase SHA-256 of the exact source bytes.
    release : str
        Expected release identifier, compared exactly.

    Returns
    -------
    _FilterMatrix
        CSR matrix with output rows and input columns, both reordered by
        increasing degree, order and C before S. Includes retained band,
        release and source SHA-256 for downstream support operations.

    Notes
    -----
    This is a dimensionless transfer between explicitly labelled, fully
    normalised coefficient spaces, not a provider DDK binary decoder.
    Rectangular operators and explicitly zero rows are permitted.
    Duplicate labels or coordinates, including duplicate zeros, are
    refused rather than combined. Weights use finite binary64 magnitudes;
    a nonzero number that would underflow to zero is refused.
    """
    if not isinstance(release, str) or not release.strip():
        raise ValueError("Explicit release required")
    raw = Path(path).read_bytes()
    source = sha256(raw).hexdigest()
    if source != _digest(digest):
        raise ValueError("Filter source digest mismatch")

    table = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_object, parse_float=Decimal
    )
    if not isinstance(table, dict) or set(table) != {
        "format",
        "release",
        "normalisation",
        "band",
        "input_keys",
        "output_keys",
        "entries",
    }:
        raise ValueError("Unrecognised filter table fields")
    if (
        table["format"] != "labelled-sparse-v1"
        or table["release"] != release
        or table["normalisation"] != "fully_normalized"
    ):
        raise ValueError("Incompatible format, release or normalisation")
    band = table["band"]
    if (
        not isinstance(band, list)
        or len(band) != 2
        or any(type(n) is not int for n in band)
        or not 0 <= band[0] <= band[1]
    ):
        raise ValueError("Invalid degree band")
    inputs = _order(table["input_keys"], band)
    outputs = _order(table["output_keys"], band)
    ii = {key: i for i, key in enumerate(inputs)}
    oo = {key: i for i, key in enumerate(outputs)}
    seen = set()
    rows, cols, values = [], [], []
    if not isinstance(table["entries"], list):
        raise ValueError("Expected labelled sparse entries")
    for entry in table["entries"]:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("Expected labelled sparse entry")
        o, i, weight = entry
        o, i = _key(o, band), _key(i, band)
        if o not in oo or i not in ii:
            raise ValueError("Undeclared input or output key")
        location = oo[o], ii[i]
        if location in seen:
            raise ValueError("Duplicate sparse coordinate")
        seen.add(location)
        if type(weight) not in (int, Decimal):
            raise ValueError("Expected finite real weight")
        try:
            value = float(weight)
        except OverflowError as exc:
            raise ValueError("Expected finite real weight") from exc
        if not np.isfinite(value) or (value == 0 and weight != 0):
            raise ValueError("Weight outside finite binary64 support")
        rows.append(location[0])
        cols.append(location[1])
        values.append(value)
    matrix = csr_matrix((values, (rows, cols)), shape=(len(outputs), len(inputs)))
    return _FilterMatrix(matrix, inputs, outputs, tuple(band), release, source)
