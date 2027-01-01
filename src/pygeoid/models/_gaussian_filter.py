"""Apply one explicit Gaussian transfer to an already aligned model."""

from ._degree_filter import _model_filters


def _gaussian_filter(
    model, *, length, definition, radius, complete, identity, previous
):
    """Return filtered field and explicit caller-maintained filter history."""
    previous = tuple(previous)
    if not isinstance(identity, str) or not identity.strip() or previous:
        raise ValueError("Require an unfiltered field and explicit filter identity")
    degrees, weights, filtered = _model_filters(
        model,
        cutoff=model.degree,
        transition_width=0,
        gaussian_length=length,
        definition=definition,
        gaussian_radius=radius,
        complete=complete,
        truncate=False,
    )
    return degrees, weights, filtered, (*previous, identity)
