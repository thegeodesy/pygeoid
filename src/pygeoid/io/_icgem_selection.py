"""Exact selection from caller-supplied pinned static file descriptors."""

from ._catalogue import Dataset


def _select_icgem(
    entries, *, model, edition, representation, member=None, provider=None
):
    """Return the unique Dataset and declared member for an exact identity.

    Use "gfc" for a plain file or "zip" with the exact member name.
    Entries are (model, representation, member, Dataset) tuples supplied
    by the caller. No accession is inferred from a filename, and no
    member is inspected. An omitted provider is allowed only when unique.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Expected a model name")
    if representation not in ("gfc", "zip"):
        raise ValueError("Expected gfc or zip representation")
    if representation == "zip":
        if (
            not isinstance(member, str)
            or not member.strip()
            or member.endswith("/")
            or "\x00" in member
        ):
            raise ValueError("Select an exact non-directory ZIP member")
    elif member is not None:
        raise ValueError("A plain GFC file has no member")
    matches = []
    other_editions = False
    for name, kind, selected_member, dataset in entries:
        if not isinstance(dataset, Dataset):
            raise TypeError("Expected Dataset catalogue entries")
        if (name, kind) != (model, representation):
            continue
        if provider is not None and provider != dataset.provider:
            continue
        if dataset.file.edition != edition:
            if selected_member == member:
                other_editions = True
            continue
        if selected_member == member:
            matches.append(dataset)
    if not matches:
        if other_editions:
            raise ValueError("Requested edition unavailable; other editions exist")
        raise ValueError("Missing exact static catalogue identity")
    if len(matches) != 1:
        ids = {(d.provider, d.file.id) for d in matches}
        if len(ids) < len(matches):
            raise ValueError("Conflicting declarations for pinned identity")
        raise ValueError("Ambiguous static catalogue identity")
    result = matches[0]
    if any(
        not isinstance(x, str) or not x.strip()
        for x in (
            result.provider,
            result.terms,
            result.citation,
            result.digest_source,
            result.file.url,
        )
    ):
        raise ValueError("Missing source or attribution metadata")
    return result, member
