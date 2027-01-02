"""Position-sensitive inventory of static ICGEM header annotations."""

from typing import NamedTuple

from ._icgem import _KEYS
from ._record_index import _record_index, _section_records


class _Annotation(NamedTuple):
    ordinal: int
    section: str
    keyword: bytes | None
    raw: bytes


class _AnnotationChange(NamedTuple):
    ordinal: int
    status: str
    source: _Annotation | None
    candidate: _Annotation | None


def _tail(ordinal, section, key, record, width):
    tokens = tuple(record.tokens())
    if len(tokens) < width:
        # An incomplete declaration is lexical evidence, too.
        return _Annotation(ordinal, section, key, record.raw)
    raw = record.raw[tokens[width - 1][2] - record.start :]
    if raw not in (b"", b"\n", b"\r\n"):
        return _Annotation(ordinal, section, key, raw)
    return None


def _snapshot(path, member, size_limit, line_limit, index_limit):
    with _record_index(
        path,
        member=member,
        source_limit=size_limit,
        content_limit=size_limit,
        line_limit=line_limit,
        index_limit=index_limit,
    ) as index:
        identity = (index.source_digest, index.content_digest, index.member)
        annotations = {}
        reset = None
        for ordinal, section, key, record in _section_records(index):
            if section == "reset":
                # A subsequent reset makes the previous marker part of the
                # preamble; retain its full bytes rather than its suffix.
                if reset is not None:
                    i, k, rec = reset
                    annotations[i] = _Annotation(i, "preamble", k, rec.raw)
                reset = (ordinal, key, record)
                continue
            if section == "end":
                tail = _tail(ordinal, section, key, record, 1)
                if tail is not None:
                    annotations[ordinal] = tail
                break
            if (
                section == "header"
                and key is not None
                and key.decode("latin-1") in _KEYS
            ):
                annotation = _tail(ordinal, section, key, record, 2)
            else:
                annotation = _Annotation(ordinal, section, key, record.raw)
            if annotation is not None:
                annotations[ordinal] = annotation
        else:
            raise ValueError("Missing end_of_head")
        if reset is not None:
            ordinal, key, record = reset
            tail = _tail(ordinal, "reset", key, record, 1)
            if tail is not None:
                annotations[ordinal] = tail
        return identity, annotations


def _header_annotations(
    source,
    candidate,
    *,
    source_member=None,
    candidate_member=None,
    size_limit=16 << 20,
    line_limit=65536,
    index_limit=32 << 20,
):
    r"""Compare annotations at the same physical header line positions.

    Parameters
    ----------
    source, candidate : path-like
        Original and candidate local static ICGEM sources.
    source_member, candidate_member : str, optional
        Exact ZIP member selectors.
    size_limit, line_limit, index_limit : int, optional
        Separate byte budgets for each source and its selected content,
        physical line, and packed record index, respectively.

    Returns
    -------
    dict
        Source and candidate identities (container digest, content digest,
        member), ordered annotation inventories, and changed positions.
        Each change has status 'removed', 'added' or 'changed', and
        retains both annotations where present. Ordinals are zero-based.

    Notes
    -----
    The full bytes of preamble, unrecognised and blank header lines are
    retained. For recognised static declarations, only the suffix following
    the value token is an annotation; for header markers, the suffix
    follows the marker. Whitespace-only suffixes are retained except a
    bare line ending. Annotation line endings and separators are compared
    exactly. Repeated keywords do not collapse into a mapping by keyword.
    Moving text to a different ordinal is not preservation at its original
    position. This is a lexical audit, not scientific header validation
    or comparison of the coefficient records after the end marker.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     a, b = Path(directory) / "a", Path(directory) / "b"
    ...     _ = a.write_bytes(b"note  twice\nend_of_head\n")
    ...     _ = b.write_bytes(b"note twice\nend_of_head\n")
    ...     result = _header_annotations(a, b)
    >>> result["changes"][0].status
    'changed'
    """
    args = (size_limit, line_limit, index_limit)
    source_identity, left = _snapshot(source, source_member, *args)
    candidate_identity, right = _snapshot(candidate, candidate_member, *args)
    changes = []
    for ordinal in sorted(left.keys() | right.keys()):
        a, b = left.get(ordinal), right.get(ordinal)
        if a == b:
            continue
        status = "added" if a is None else "removed" if b is None else "changed"
        changes.append(_AnnotationChange(ordinal, status, a, b))
    return dict(
        source_identity=source_identity,
        candidate_identity=candidate_identity,
        source_annotations=tuple(left[i] for i in sorted(left)),
        candidate_annotations=tuple(right[i] for i in sorted(right)),
        changes=tuple(changes),
    )
