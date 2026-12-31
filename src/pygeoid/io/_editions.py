"""Reopen supported Colorado originals without consulting discovery."""

from types import MappingProxyType

from thegeodesy.data import DatasetManifest

from ._catalogue import _RETAINED_COLORADO, VerifiedDataset

# These exact editions have known reader conventions. A new default needs
# separate approval before it can be used for replay.
_LAND = ("colorado.land", "ngs-2021")
_MS05 = ("colorado.ms05", "median-debiased-1hz")


def _index(entries):
    approved = {}
    for entry in entries:
        key = entry.file.id, entry.file.edition
        if key in approved:
            raise ValueError(f"Conflicting catalogue entries for {key!r}")
        approved[key] = entry
    return MappingProxyType(approved)


# The two survey readers cover only part of a saved selection. RefB and
# GPSBM also have retained pins and attribution, independent of discovery.
_APPROVED = _index(_RETAINED_COLORADO)


def _approved(key):
    try:
        return _APPROVED[key]
    except KeyError:
        raise ValueError(f"Unsupported Colorado edition {key!r}") from None


def resolve_saved(manifest: DatasetManifest, *, root) -> tuple[VerifiedDataset, ...]:
    """Verify a saved selection under its current root, in manifest order.

    Each entry must match the complete approved file declaration, including
    its original relative name. Use Dataset.verify_local for renamed copies.
    Keep editions sharing an ID in separate manifests.
    """
    if not isinstance(manifest, DatasetManifest):
        raise TypeError("Expected a DatasetManifest")

    chosen = []
    for file in manifest.entries:
        entry = _approved((file.id, file.edition))
        if file != entry.file:
            raise ValueError(f"{file.id}: saved file differs from the approved edition")
        chosen.append(entry)

    # Verify the trusted descriptors, never paths or digests supplied by a job.
    paths = DatasetManifest(tuple(d.file for d in chosen)).verify(root)
    return tuple(VerifiedDataset(d, paths[d.file.id]) for d in chosen)
