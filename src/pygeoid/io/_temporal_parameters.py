"""Sparse parameter identities and uncertainty evidence for indexed records."""

from typing import NamedTuple

from ._icgem import _ERRORS
from ._record_index import _RecordIndex
from ._temporal_source import _temporal_source


class _ParameterKey(NamedTuple):
    source: str
    member: str | None
    window: tuple[str, str] | None
    degree: int
    order: int
    term: str
    channel: str
    period: float | None
    origin: str | None


class _Parameter(NamedTuple):
    value: float
    calibrated: float | None
    formal: float | None
    ordinal: int


class _ParameterInventory(NamedTuple):
    source_digest: str
    content_digest: str
    member: str | None
    independent: bool | None
    parameters: dict[_ParameterKey, _Parameter]


def _temporal_parameters(index, *, source=None, independent=None):
    """Map explicitly indexed coefficient parameters to sparse identities.

    Parameters
    ----------
    index : _RecordIndex
        Open verified ICGEM record index.
    source : str, optional
        Caller-declared stable edition identity. Defaults to the original
        container SHA-256. Supply the same label only for representations
        of the same source, e.g. a permutation of its rows. The actual
        container and content digests are retained separately.
    independent : bool or None, optional
        Caller declaration of independence among distinct parameters within
        each error type. None means unknown; no independence is inferred.

    Returns
    -------
    _ParameterInventory
        Verified snapshot identity, declared independence status and mapping
        from hashable parameter keys to values, separate standard errors and
        physical record ordinals. None denotes an absent error, not zero.

    Notes
    -----
    Keys do not contain physical row positions. They include the exact
    archive member, harmonic degree/order, term, C/S channel, period in
    years and original civil origin/half-open interval labels. Static
    parameters have neither interval nor origin; version one temporal
    parameters have an origin from their base but no declared interval.
    Legacy dot and trnd denote the same linear term. Zonal S entries retain
    the declared inactive sine value and its error tokens. Coefficients and
    errors retain source units (rates per year for linear terms).
    This inventory neither resolves time nor combines errors, establishes
    covariance, or fills absent coefficients.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io._record_index import _record_index
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "example.gfc"
    ...     _ = path.write_text("errors formal\\nmax_degree 1\\nend_of_head\\n"
    ...                         "gfct 1 1 1 0 0 2 20240101\\n")
    ...     with _record_index(path, source_limit=1000, content_limit=1000,
    ...                        line_limit=100, index_limit=1000) as index:
    ...         result = _temporal_parameters(index, source="example")
    >>> key = _ParameterKey("example", None, None, 1, 1, "gfct", "C",
    ...                     None, "20240101")
    >>> result.parameters[key]
    _Parameter(value=1.0, calibrated=None, formal=0.0, ordinal=3)
    >>> result.independent is None
    True
    """
    if not isinstance(index, _RecordIndex):
        raise TypeError("Expected verified record index")
    if source is None:
        source = index.source_digest
    if not isinstance(source, str) or not source or source.strip() != source:
        raise ValueError("Expected non-empty source identity")
    if independent is not None and type(independent) is not bool:
        raise ValueError("Expected explicit independence status")
    header, static, temporal, _ = _temporal_source(index)
    result = {}

    def add(harmonic, term, window, origin, period, values, errors, ordinal):
        for i, channel in enumerate(("C", "S")):
            key = _ParameterKey(
                source, index.member, window, *harmonic, term, channel, period, origin
            )
            if key in result:
                raise ValueError("Repeated parameter identity")
            result[key] = _Parameter(
                values[i],
                errors.get("calibrated", (None, None))[i],
                errors.get("formal", (None, None))[i],
                ordinal,
            )

    names = _ERRORS[header[b"errors"]]
    for harmonic, (ordinal, _, values) in static.items():
        errors = {name: values[2 + 2 * i : 4 + 2 * i] for i, name in enumerate(names)}
        add(harmonic, "gfc", None, None, None, values, errors, ordinal)

    for harmonic, groups in temporal.items():
        if header.get(b"format") == "icgem2.0":
            for window, terms in groups:
                for (kind, period), term in terms.items():
                    add(
                        harmonic,
                        kind,
                        window,
                        term["origin"].raw,
                        period,
                        term["values"],
                        term["errors"],
                        term["location"],
                    )
        else:
            origin = groups["gfct", None]["date"].raw
            for (kind, period), term in groups.items():
                add(
                    harmonic,
                    kind,
                    None,
                    origin,
                    period,
                    (term["C"], term["S"]),
                    term["errors"],
                    term["location"],
                )
    return _ParameterInventory(
        index.source_digest, index.content_digest, index.member, independent, result
    )
