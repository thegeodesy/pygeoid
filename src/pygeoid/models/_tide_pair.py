"""Explicit tide harmonisation after establishing the common constants."""

from ._model_pair import _align_pair


def _tide_pair(
    left, right, *, gm, radius, target, amplitude, k20, min_degree, max_degree, complete
):
    """Convert at the common expansion reference using supplied amplitude."""
    if target not in ("tide-free", "zero-tide") or any(
        m.tide_system not in ("tide-free", "zero-tide") for m in (left, right)
    ):
        raise ValueError("Unknown or unsupported tide system")
    models = []
    for m in (left, right):
        # Discard unrequested upper degrees before rescaling, retaining
        # C20 until after any permanent tide conversion.
        convert = m.tide_system != target
        upper = max(max_degree, 2) if convert and m.degree >= 2 else max_degree
        aligned = m.select(max_degree=upper).with_reference(gm=gm, radius=radius)
        if convert:
            aligned = aligned.to_tide_system(target, amplitude=amplitude, k20=k20)
        models.append(aligned)
    return _align_pair(
        *models,
        min_degree=min_degree,
        max_degree=max_degree,
        gm=gm,
        radius=radius,
        complete=complete,
    )
