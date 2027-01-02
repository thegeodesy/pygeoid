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

    def revalidate_listing(self, html, *, history, approved_origins, entries):
        """Revalidate a restored selection against supplied offline evidence.

        Parameters
        ----------
        html : str
            Original listing text, hashed as UTF-8 without normalisation.
        history : iterable of str
            Saved inclusive redirect trail; must equal the recorded trail.
        approved_origins : iterable of tuple
            Independently approved redirect origins (scheme, host, port).
        entries : iterable
            Caller-supplied pinned (model, representation, member, Dataset)
            descriptors, as for :meth:`from_listing`.

        Returns
        -------
        GlobalModelSelection
            This selection, after exact validation of the listing digest,
            redirect history, provider, edition, member and complete
            descriptor, including attribution. No fetch or decode occurs.

        Raises
        ------
        ValueError
            If any recorded evidence differs or the selection is ambiguous.

        Notes
        -----
        This checks consistency against independently retained evidence, not
        authenticity of a coordinated replacement of all saved records.
        Local model bytes must still be checked by :meth:`open`.

        Examples
        --------
        >>> from pygeoid.io import GlobalModelSelection, datasets
        >>> entry = next(d for d in datasets("icgem") if d.file.id == "icgem.egm96")
        >>> page = "https://icgem.gfz.de/models"
        >>> html = f'<a href="{entry.file.url}">EGM96</a>'
        >>> evidence = dict(history=(page,), approved_origins=(),
        ...     entries=[("EGM96", "gfc", None, entry)])
        >>> selected = GlobalModelSelection.from_listing(
        ...     html, requested=page, final=page, model="EGM96",
        ...     edition=entry.file.edition, representation="gfc",
        ...     catalogue_id=entry.file.id, sha256=entry.file.sha256, **evidence)
        >>> selected.revalidate_listing(html, **evidence) is selected
        True
        """
        from hashlib import sha256 as hash_bytes

        if (
            not isinstance(html, str)
            or hash_bytes(html.encode("utf-8")).hexdigest() != self.listing_sha256
        ):
            raise ValueError("Saved listing digest mismatch")
        chain = tuple(history)
        if chain != self.history:
            raise ValueError("Saved redirect history mismatch")
        checked = self.from_listing(
            html,
            requested=self.requested,
            final=self.final,
            history=chain,
            approved_origins=approved_origins,
            entries=entries,
            model=self.model,
            edition=self.dataset.file.edition,
            representation=self.representation,
            catalogue_id=self.dataset.file.id,
            sha256=self.dataset.file.sha256,
            member=self.member,
            provider=self.dataset.provider,
        )
        if checked != self:
            raise ValueError("Saved listing descriptor mismatch")
        return self

    def open(
        self,
        path,
        *,
        name,
        body,
        degree,
        tide_system,
        digest,
        frame=None,
        zero_degrees=(),
    ):
        """Open a selected static model from explicitly supplied local bytes.

        Parameters
        ----------
        path : path-like or VerifiedDataset
            Local original file under any name, or a verified catalogue
            cache entry. Its dataset must match this selection exactly.
            The actual bytes are verified again without fetching any data.
        name, body : str
            Expected scientific header model name and central body.
        degree : int
            Expected maximum spherical harmonic degree.
        tide_system : str or None
            Expected permanent tide convention, e.g. 'zero-tide', or None
            for unknown.
        digest : str
            Expected SHA-256 of the GFC content (not the ZIP container).
        frame : str, optional
            Explicit body-fixed frame, as for GlobalGravityModel.from_file.
        zero_degrees : iterable of int, optional
            Entirely absent degrees explicitly declared zero. Unnormalised
            files require complete support, as for GlobalGravityModel.from_file.

        Returns
        -------
        GlobalGravityModel
            Model decoded from the checked snapshot. Source notes retain
            catalogue identity and attribution. The selection retains the
            complete listing evidence and licence metadata.

        Raises
        ------
        ValueError
            For mismatched cache metadata, bytes, selected member or
            scientific expectations.
        FileNotFoundError
            If the supplied original is absent.
        NotImplementedError
            If unnormalised coefficients require scaled conversion and
            the installed thegeodesy lacks support (added in 0.0.22).

        Examples
        --------
        The selection alone does not provide the model bytes.

        >>> from tempfile import TemporaryDirectory
        >>> from pathlib import Path
        >>> from pygeoid.io import GlobalModelSelection, datasets
        >>> entry = next(d for d in datasets("icgem") if d.file.id == "icgem.egm96")
        >>> page = "https://icgem.gfz.de/models"
        >>> selected = GlobalModelSelection.from_listing(
        ...     f'<a href="{entry.file.url}">EGM96</a>', requested=page,
        ...     final=page, history=[page], approved_origins=(),
        ...     entries=[("EGM96", "gfc", None, entry)], model="EGM96",
        ...     edition=entry.file.edition, representation="gfc",
        ...     catalogue_id=entry.file.id, sha256=entry.file.sha256,
        ... )
        >>> with TemporaryDirectory() as root:
        ...     try:
        ...         selected.open(Path(root) / "missing.gfc", name="EGM96",
        ...             body="Earth", degree=360, tide_system="tide_free",
        ...             digest=entry.file.sha256, zero_degrees=(1,))
        ...     except FileNotFoundError:
        ...         print("Supply original bytes")
        Supply original bytes
        """
        from dataclasses import replace
        from pathlib import Path

        from ._catalogue import VerifiedDataset
        from ._coefficient_stream import _CONTENT_LIMIT, _SOURCE_LIMIT
        from ._model_input import _decode_model_snapshot
        from ._pinned_source import _check_pinned
        from ._verified_coefficients import _verified_coefficients

        if isinstance(path, VerifiedDataset):
            if path.dataset != self.dataset:
                raise ValueError("Stale verified cache metadata")
            path = path.path
        with _verified_coefficients(
            self.dataset,
            path,
            member=self.member,
            source_limit=_SOURCE_LIMIT,
            content_limit=_CONTENT_LIMIT,
        ) as (stream, source, content, member):
            if not isinstance(digest, str) or content != digest:
                raise ValueError("Pinned member digest mismatch")
            model = _decode_model_snapshot(
                stream, Path(path), source, content, member, frame, zero_degrees
            )
        _check_pinned(
            self,
            model,
            name=name,
            body=body,
            degree=degree,
            tide_system=tide_system,
            digest=digest,
        )
        notes = (*model.source.notes, *_catalogue_notes(self))
        return replace(model, source=replace(model.source, notes=notes))


def _catalogue_notes(selection):
    """Preserve the catalogue attribution separately from decoding notes."""
    dataset = selection.dataset
    return (
        f"Catalogue {dataset.file.id}, edition {dataset.file.edition}",
        f"Provider: {dataset.provider}",
        f"Citation: {dataset.citation}",
        f"Terms: {dataset.terms}",
        f"Listing SHA-256 {selection.listing_sha256}",
    )
