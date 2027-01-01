"""Optional matched-sphere inverse load on published foundation."""

from ._model import GravityModel, _label


def _water_height(
    model,
    *,
    reference_identity,
    complete,
    frame,
    normalisation,
    radius,
    mean_density,
    density,
    k_prime,
    degree_zero,
    degree_one,
):
    """Return reference identity and metre coefficients; no inferred geocentre."""
    import thegeodesy.earth as earth

    if not hasattr(earth, "inverse_surface_load_coefficients"):
        raise NotImplementedError(
            "inverse_surface_load_coefficients requires thegeodesy 0.0.22"
        )
    _label(reference_identity)
    if (
        not isinstance(model, GravityModel)
        or complete is not True
        or model.first_degree != 0
        or frame is None
        or model.frame != frame
        or model.radius != radius
    ):
        raise ValueError("Explicit matching complete anomaly and reference required")
    if model.source and any("omitted" in note.lower() for note in model.source.notes):
        raise ValueError("Incomplete coefficient support")
    return reference_identity, earth.inverse_surface_load_coefficients(
        model.coefficients,
        radius=radius,
        mean_density=mean_density,
        density=density,
        k_prime=k_prime,
        frame=frame,
        normalisation=normalisation,
        degree_zero=degree_zero,
        degree_one=degree_one,
    )
