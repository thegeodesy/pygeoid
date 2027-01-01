"""Validate ordered monthly models without allocating a dense stack."""

from ._model import GravityModel, _range


def _monthly_stack(rows, *, min_degree, max_degree, complete):
    """Yield each label and validated model or explicit gap."""
    if complete is not True:
        raise ValueError("Require complete support declaration")
    _range(min_degree, max_degree, 0, 2190)
    seen = set()
    first = None
    for label, model in rows:
        if not isinstance(label, str) or not label.strip() or label in seen:
            raise ValueError("Invalid or repeated month label")
        seen.add(label)
        if model is not None:
            if (
                not isinstance(model, GravityModel)
                or model.frame is None
                or model.tide_system is None
                or (
                    model.source
                    and any("omitted" in note.lower() for note in model.source.notes)
                )
            ):
                raise ValueError("Unknown model convention or support")
            if first is None:
                first = model
            if any(
                getattr(model, k) != getattr(first, k)
                for k in (
                    "body",
                    "frame",
                    "tide_system",
                    "gm",
                    "radius",
                    "degree",
                    "first_degree",
                )
            ) or set(model.errors) != set(first.errors):
                raise ValueError("Inconsistent monthly models")
            model = model.select(min_degree=min_degree, max_degree=max_degree)
        yield label, model
