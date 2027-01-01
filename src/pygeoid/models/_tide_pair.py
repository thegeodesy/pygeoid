"""Explicit tide harmonisation at the original processing radii."""

from thegeodesy import u

from ._model import _constant
from ._model_pair import _align_pair


def _tide_pair(
    left,
    right,
    *,
    gm,
    radius,
    target,
    amplitude,
    k20,
    min_degree,
    max_degree,
    complete,
    processing_radii,
):
    """Apply the C20 correction at each original processing radius.

    Mäkinen (2021), section 2.4.2, equations (27)–(30), specifies
    the original scale r0 for restoring the permanent tide. Its external
    potential varies as k20 A'' (r0/a)^2 (r0/r)^3. Changing the comparison
    radius must preserve this potential. Supply both original radii
    explicitly, even if they coincide with the comparison radius.
    """
    if target not in ("tide-free", "zero-tide") or any(
        m.tide_system not in ("tide-free", "zero-tide") for m in (left, right)
    ):
        raise ValueError("Unknown or unsupported tide system")
    models = []
    for m, original in zip((left, right), processing_radii, strict=True):
        original = _constant(original, u.m)
        # Discard unrequested upper degrees before rescaling, retaining
        # C20 until after any permanent tide conversion.
        convert = m.tide_system != target
        upper = max(max_degree, 2) if convert and m.degree >= 2 else max_degree
        aligned = m.select(max_degree=upper)
        if convert:
            if aligned.radius != original:
                aligned = aligned.with_reference(gm=m.gm, radius=original)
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
