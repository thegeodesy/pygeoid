"""Strict text exclusion flags aligned to labelled point evaluations."""

from collections.abc import Mapping, Set

from pygeoid.models._gravity import _ids


def _point_exclusions(
    stream, *, ids, delimiter="whitespace", max_rows=None, line_limit=65536
):
    """Read an explicit exclusion flag for every input evaluation ID.

    Parameters
    ----------
    stream : iterable of str
        Headerless two-column text (ID, excluded). The only flag tokens
        are lowercase ``true`` and ``false``. Do not supply comments,
        quoted fields or blank rows.
    ids : iterable of str
        Existing unique, ordered evaluation identities, for example
        ``PointTable.sites.ids``. For a point table these are physical
        input line numbers, not station names. No numeric conversion,
        case folding or positional matching of identifiers is performed.
    delimiter : {'whitespace', ',', ';', '\\t'}, optional
        Explicit field separator; surrounding whitespace is ignored as in
        the point input reader.
    max_rows, line_limit : int, optional
        Positive physical line and per-line character budgets. The row
        budget defaults to the number of expected IDs.

    Returns
    -------
    tuple of bool
        Flags in the original evaluation order. True excludes a point;
        False retains it. All-excluded input is valid and no point is
        removed from the returned mask.

    Raises
    ------
    TypeError, ValueError
        For invalid identities, mismatched or duplicate rows, non-boolean
        tokens, or an exceeded budget.

    Examples
    --------
    >>> from io import StringIO
    >>> _point_exclusions(StringIO("3 true\\n1 false\\n"), ids=("1", "3"))
    (False, True)
    """
    if isinstance(stream, (str, bytes, Mapping, Set)):
        raise TypeError("Expected ordered text rows")
    ids = _ids(ids)
    max_rows = len(ids) if max_rows is None else max_rows
    if delimiter not in ("whitespace", ",", ";", "\t") or any(
        type(v) is not int or v <= 0 for v in (max_rows, line_limit)
    ):
        raise ValueError("Invalid exclusion layout or budget")
    expected = set(ids)
    flags = {}
    for number, line in enumerate(stream, 1):
        if not isinstance(line, str):
            raise TypeError("Expected text exclusion rows")
        if number > max_rows or len(line) > line_limit:
            raise ValueError("Point exclusion stream budget exceeded")
        text = line.removesuffix("\n").removesuffix("\r")
        if "\r" in text or "\n" in text:
            raise ValueError(f"Expected one physical exclusion row at line {number}")
        tokens = (
            text.split()
            if delimiter == "whitespace"
            else [x.strip() for x in text.split(delimiter)]
        )
        if len(tokens) != 2 or any(
            not t or any(c.isspace() or not c.isprintable() for c in t) for t in tokens
        ):
            raise ValueError(f"Wrong exclusion field count at line {number}")
        key, flag = tokens
        if key not in expected:
            raise ValueError(f"Unmatched evaluation ID at line {number}: {key!r}")
        if key in flags:
            raise ValueError(f"Duplicate evaluation ID at line {number}: {key!r}")
        if flag not in ("true", "false"):
            raise ValueError(f"Non-boolean exclusion flag at line {number}")
        flags[key] = flag == "true"
    if flags.keys() != expected:
        raise ValueError("Missing exclusion flags for expected evaluation IDs")
    return tuple(flags[key] for key in ids)
