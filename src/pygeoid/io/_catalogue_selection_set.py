"""Offline consistency checks across already pinned catalogue selections."""

from collections.abc import Mapping, Set

from thegeodesy.data import DatasetFile

from ._archive_manifest import _digest
from ._catalogue import Dataset
from ._icgem_selection import _select_icgem
from ._listed_model import GlobalModelSelection


def _catalogue_selection_set(selections):
    """Validate an ordered sequence of pinned static model selections.

    Parameters
    ----------
    selections : iterable of GlobalModelSelection
        Nonempty ordered selections previously made from saved listings.
        Each must retain its catalogue descriptor and exact member (None
        for a plain GFC file).

    Returns
    -------
    tuple of GlobalModelSelection
        Original selections in caller order, including repeated identical
        pins. No source or attribution metadata is replaced.

    Raises
    ------
    TypeError, ValueError
        For unordered, empty or invalid selections, or conflicting pins.

    Notes
    -----
    Within a provider, a catalogue file ID and edition, or a listing model
    name and edition, must not identify different SHA-256 file digests for
    the same member. Different explicit members, providers or editions
    are distinct comparisons. Member names are compared exactly, without
    case folding or path rewriting. The file digest identifies the whole
    original file (ZIP container if applicable), not individual member
    bytes. This is a consistency check, not a revalidation of listing or
    local coefficient bytes; the caller must still supply that evidence.
    No file is opened and no selection is fetched or decoded.

    Examples
    --------
    >>> from pygeoid.io import GlobalModelSelection, datasets
    >>> d = datasets("icgem")[0]
    >>> page = "https://icgem.gfz.de/models"
    >>> s = GlobalModelSelection.from_listing(
    ...     f'<a href="{d.file.url}">EGM96</a>', requested=page, final=page,
    ...     history=[page], approved_origins=(),
    ...     entries=[("EGM96", "gfc", None, d)], model="EGM96",
    ...     edition=d.file.edition, representation="gfc",
    ...     catalogue_id=d.file.id, sha256=d.file.sha256)
    >>> _catalogue_selection_set([s, s]) == (s, s)
    True
    """
    if isinstance(selections, (str, bytes, Mapping, Set)):
        raise TypeError("Expected ordered catalogue selections")
    chosen = tuple(selections)
    if not chosen:
        raise ValueError("Expected at least one catalogue selection")
    by_file, by_model = {}, {}
    for selection in chosen:
        if not isinstance(selection, GlobalModelSelection):
            raise TypeError("Expected GlobalModelSelection")
        dataset = selection.dataset
        if not isinstance(dataset, Dataset) or not isinstance(
            dataset.file, DatasetFile
        ):
            raise TypeError("Expected pinned Dataset and DatasetFile")
        file = dataset.file
        digest = _digest(file.sha256)
        _digest(selection.listing_sha256)
        # Reuse the exact selection's validation of member/representation,
        # provider and attribution; do not ask for new listing evidence.
        _select_icgem(
            [(selection.model, selection.representation, selection.member, dataset)],
            model=selection.model,
            edition=file.edition,
            representation=selection.representation,
            member=selection.member,
            provider=dataset.provider,
        )
        for seen, name in ((by_file, file.id), (by_model, selection.model)):
            key = (dataset.provider, name, file.edition, selection.member)
            if seen.setdefault(key, digest) != digest:
                raise ValueError("Conflicting SHA-256 for pinned edition and member")
    return chosen
