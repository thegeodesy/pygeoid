"""Resolve a pinned model from saved listing bytes and verified URL history."""

import re
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class GlobalModelSelection:
    """Record a selected model edition and the evidence for its identity.

    Use :meth:`from_listing` to check a saved listing against a catalogue.
    The dataset retains the edition, licence terms, citation and file digest.
    The listing digest identifies the supplied text encoded as UTF-8.
    """

    requested: str
    final: str
    dataset: Dataset
    member: str | None
    history: tuple[str, ...]
    listing_sha256: str
    model: str
    representation: str

    @classmethod
    def from_listing(
        cls,
        html,
        *,
        requested,
        final,
        history,
        approved_origins,
        entries,
        model,
        edition,
        representation,
        catalogue_id,
        sha256,
        member=None,
        provider=None,
    ):
        """Select one exact edition from supplied offline listing text.

        Parameters
        ----------
        html : str
            Saved listing text (UTF-8 for its recorded digest).
        requested, final : str
            Initial and final listing URLs.
        history : iterable of str
            Inclusive redirect trail.
        approved_origins : iterable of tuple
            Approved redirect origins (scheme, host, port).
        entries : iterable
            Explicit (model, representation, member, Dataset) records.
        model, edition, representation, catalogue_id, sha256 : str
            Expected scientific listing identity, catalogue file ID and digest.
        member, provider : str, optional
            Exact file name for a ZIP member, required for a ZIP selection.
            Omit the provider only for an unambiguous selection.

        Returns
        -------
        GlobalModelSelection
            Matched catalogue entry with the listing digest and URL history.
            No model file is fetched or decoded.

        Raises
        ------
        ValueError
            If the redirect chain, link, edition or catalogue identity is
            missing, ambiguous or inconsistent.

        Examples
        --------
        Match a synthetic listing to an existing local catalogue entry.

        >>> from pygeoid.io import GlobalModelSelection, datasets
        >>> entry = next(d for d in datasets("icgem") if d.file.id == "icgem.egm96")
        >>> page = "https://icgem.gfz.de/models"
        >>> html = f'<a href="{entry.file.url}">EGM96</a>'
        >>> selected = GlobalModelSelection.from_listing(
        ...     html, requested=page, final=page, history=[page],
        ...     approved_origins=(), entries=[("EGM96", "gfc", None, entry)],
        ...     model="EGM96", edition="icgem-1996", representation="gfc",
        ...     catalogue_id="icgem.egm96", sha256=entry.file.sha256,
        ... )
        >>> selected.dataset.file.edition
        'icgem-1996'
        """
        from hashlib import sha256 as hash_bytes

        chain = tuple(history)
        listed = _listed_model(
            html,
            requested=requested,
            final=final,
            history=chain,
            approved_origins=approved_origins,
            entries=entries,
            model=model,
            edition=edition,
            representation=representation,
            member=member,
            provider=provider,
        )
        if (listed.dataset.file.id, listed.dataset.file.sha256) != (
            catalogue_id,
            sha256,
        ):
            raise ValueError("Stale pinned catalogue identity")
        return cls(
            *listed,
            chain,
            hash_bytes(html.encode("utf-8")).hexdigest(),
            model,
            representation,
        )
