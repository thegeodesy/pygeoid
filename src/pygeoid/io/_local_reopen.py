"""Replay the exact recorded coefficient source at an explicit local path."""

from dataclasses import replace

from pygeoid.models import ModelSource

from ._icgem import read_icgem


def _local_reopen(source, path, *, frame, zero_degrees):
    """Decode the verified snapshot and compare all recorded source notes."""
    if not isinstance(source, ModelSource):
        raise TypeError("Expected ModelSource")
    model = read_icgem(
        path, member=source.member, frame=frame, zero_degrees=zero_degrees
    )
    if replace(model.source, file=source.file) != source:
        raise ValueError("Recorded source identity or decoding notes mismatch")
    return replace(model, source=source)
