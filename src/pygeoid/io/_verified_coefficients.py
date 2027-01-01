"""Verified selected streams for explicitly pinned local catalogue entries."""

from contextlib import contextmanager

from ._catalogue import Dataset
from ._coefficient_stream import _coefficient_stream


@contextmanager
def _verified_coefficients(dataset, path, *, member=None, content_limit, source_limit):
    """Yield the verified selected snapshot only if its enclosing digest matches."""
    if not isinstance(dataset, Dataset):
        raise TypeError("Expected an explicit Dataset")
    if any(type(v) is not int or v <= 0 for v in (source_limit, content_limit)):
        raise ValueError("Expected positive integer size budgets")
    if dataset.file.size > source_limit:
        raise ValueError("Pinned size exceeds source budget")
    verified = dataset.verify_local(path)
    if verified.stat().st_size != dataset.file.size:
        raise ValueError("Pinned size mismatch")
    with _coefficient_stream(
        verified,
        member=member,
        source_limit=dataset.file.size,
        content_limit=content_limit,
    ) as (stream, source, content, selected):
        if source != dataset.file.sha256:
            raise ValueError("Pinned snapshot digest mismatch")
        yield stream, source, content, selected
