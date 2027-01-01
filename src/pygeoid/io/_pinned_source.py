"""Validate scientific identity after an offline pinned decode."""

from numbers import Integral

from ._catalogue_model import _catalogue_model


def _pinned_source(html, path, *, name, body, degree, tide_system, digest, **selection):
    """Require the declared science and selected content identity to match."""
    listed, model = _catalogue_model(html, path, **selection)
    _check_pinned(
        listed,
        model,
        name=name,
        body=body,
        degree=degree,
        tide_system=tide_system,
        digest=digest,
    )
    return listed, model


def _check_pinned(listed, model, *, name, body, degree, tide_system, digest):
    """Check the decoded science and identity against explicit expectations."""
    if not isinstance(degree, Integral) or isinstance(degree, bool) or degree < 0:
        raise ValueError("Expected an integer degree")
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
