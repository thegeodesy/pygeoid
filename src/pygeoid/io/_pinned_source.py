"""Validate scientific identity after an offline pinned decode."""

from numbers import Integral

from ._catalogue_model import _catalogue_model


def _pinned_source(html, path, *, name, body, degree, tide_system, digest, **selection):
    """Require the declared science and selected content identity to match."""
    if not isinstance(degree, Integral) or isinstance(degree, bool) or degree < 0:
        raise ValueError("Expected an integer degree")
    listed, model = _catalogue_model(html, path, **selection)
    source = model.source
    if (model.name, model.body, model.degree, model.tide_system) != (
        name,
        body,
        degree,
        tide_system,
    ):
        raise ValueError("Pinned scientific header mismatch")
    if source.member != listed.member or source.sha256 != listed.dataset.file.sha256:
        raise ValueError("Pinned source mismatch")
    if source.member is None:
        matched = source.sha256 == digest
    else:
        matched = f"Selected content SHA-256 {digest}" in source.notes
    if not matched:
        raise ValueError("Pinned member digest mismatch")
    return listed, model
