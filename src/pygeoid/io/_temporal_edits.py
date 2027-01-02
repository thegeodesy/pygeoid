"""Plan one source-bound edit to an explicit ICGEM 2.0 interval."""

from ._icgem import _ERRORS
from ._record_index import _plan_token_replacements, _RecordIndex, _TokenEdit
from ._temporal_output import _temporal_output
from ._temporal_source import _temporal_source


def _plan_temporal_edit(
    index,
    *,
    source_digest,
    content_digest,
    member,
    coefficient,
    window,
    kind,
    period,
    family,
    component,
    replacement,
):
    """Plan one amplitude or stated standard error token replacement.

    Parameters
    ----------
    index : _RecordIndex
        Open source-backed index of the selected member.
    source_digest, content_digest : str
        Expected SHA-256 digests of source and member bytes.
    member : str or None
        Exact selected ZIP member, or None for a plain source.
    coefficient : tuple of int
        Degree and order.
    window : tuple of str
        Exact start and end lexemes of the half-open validity interval.
    kind : {'gfct', 'trnd', 'asin', 'acos'}
        Temporal record keyword.
    period : str or None
        Exact period lexeme in years for periodic terms; None otherwise.
    family : {'coefficients', 'calibrated', 'formal'}
        Amplitude or one explicitly declared error family.
    component : {'C', 'S'}
        Coefficient channel.
    replacement : str
        One finite numeric lexeme in the original declared units and basis.

    Returns
    -------
    _EditPlan
        A single original-byte replacement for replay with _edited_records.

    Notes
    -----
    All source intervals and contribution membership are validated before
    selection. No gaps are filled, phases shifted, or error families added.
    The source and all other lexemes remain unchanged. Canonicalisation
    is a separate operation: it may discard comments and whitespace.
    """
    if not isinstance(index, _RecordIndex):
        raise TypeError("Expected verified record index")
    identity = dict(
        source_digest=source_digest, content_digest=content_digest, member=member
    )
    _plan_token_replacements(index, (), **identity)
    if (
        not isinstance(coefficient, tuple)
        or len(coefficient) != 2
        or any(type(i) is not int for i in coefficient)
        or not 0 <= coefficient[1] <= coefficient[0]
        or not isinstance(window, tuple)
        or len(window) != 2
        or any(not isinstance(t, str) for t in window)
    ):
        raise ValueError("Expected exact coefficient and interval identity")
    header, _, temporal, _ = _temporal_source(index)
    if header.get(b"format") != "icgem2.0":
        raise ValueError("Require explicit version-two validity intervals")
    matches = [
        term
        for span, terms in temporal.get(coefficient, ())
        if span == window
        for (keyword, _), term in terms.items()
        if keyword == kind and term["raw_period"] == period
    ]
    if len(matches) != 1:
        raise ValueError("Expected one matching temporal term in the exact interval")
    term = matches[0]
    errors = header[b"errors"]
    families = ("coefficients", *_ERRORS[errors])
    if family not in families or component not in ("C", "S"):
        raise ValueError("Expected a declared error family or amplitude channel")
    column = 3 + 2 * families.index(family) + (component == "S")
    width = 3 + 2 * len(families)
    raw = list(term["raw"][: width + 2 + (period is not None)])
    raw[column] = replacement
    if any(not isinstance(t, str) or not t.isprintable() for t in raw):
        raise ValueError("Invalid replacement lexeme")
    _temporal_output(
        raw, version="icgem2.0", errors=errors, max_degree=int(header[b"max_degree"])
    )
    original, lo, hi = tuple(term["record"].tokens())[column]
    edit = _TokenEdit(term["location"], lo, hi, original, replacement.encode("ascii"))
    return _plan_token_replacements(index, (edit,), **identity)
