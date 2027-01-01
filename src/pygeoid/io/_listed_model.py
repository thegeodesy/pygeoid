"""Resolve a pinned model from saved listing bytes and verified URL history."""

import re
from typing import NamedTuple
from urllib.parse import urlsplit

from ._catalogue import Dataset
from ._icgem_listing import _origin, _reconcile_listing


def _unreserved(match):
    """Normalise percent-encoded unreserved bytes without folding delimiters."""
    token = match[0]
    char = chr(int(token[1:], 16))
    if char.isascii() and (char.isalnum() or char in "-._~"):
        return char
    return token.upper()


class _ListedModel(NamedTuple):
    requested: str
    final: str
    dataset: Dataset
    member: str | None


def _listed_model(html, *, requested, final, history, approved_origins, **selection):
    """Validate the explicit inclusive redirect chain before offline selection."""
    chain = tuple(history)
    if (
        not chain
        or chain[0] != requested
        or chain[-1] != final
        or len(set(chain)) != len(chain)
    ):
        raise ValueError("Missing terminal identity or redirect loop")
    origins = set(approved_origins)
    previous = None
    seen = set()
    for url in chain:
        if not isinstance(url, str) or re.search(r"%(?![0-9a-fA-F]{2})", url):
            raise ValueError("Invalid listing URL")
        parts = urlsplit(re.sub(r"%[0-9a-fA-F]{2}", _unreserved, url))
        if (
            "#" in url
            or "\\" in url
            or any(part in (".", "..") for part in parts.path.split("/"))
            or any(c.isspace() or not c.isprintable() for c in url)
            or parts.netloc.endswith(":")
        ):
            raise ValueError("Ambiguous listing URL")
        origin = _origin(parts.geturl())
        identity = (origin, parts.path or "/", parts.query)
        if identity in seen:
            raise ValueError("Redirect loop")
        seen.add(identity)
        if previous is not None:
            if previous[0] == "https" and origin[0] != "https":
                raise ValueError("Redirect downgrade")
            if previous != origin and origin not in origins:
                raise ValueError("Unpinned redirect origin")
        previous = origin
    ds, member = _reconcile_listing(html, source_url=final, **selection)
    return _ListedModel(requested, final, ds, member)
