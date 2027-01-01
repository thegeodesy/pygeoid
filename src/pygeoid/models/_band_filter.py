"""Explicit degree-only filtering without changing the retained band."""

from ._degree_filter import _degree_filter
from ._degree_taper import _degree_taper


def _band_filter(model, *, cutoff, transition_width, complete):
    """Return active labels, transfer weights and the filtered model."""
    degrees, weights = _degree_taper(
        model.first_degree,
        model.degree,
        cutoff=cutoff,
        transition_width=transition_width,
    )
    return degrees, weights, _degree_filter(model, degrees, weights, complete=complete)
