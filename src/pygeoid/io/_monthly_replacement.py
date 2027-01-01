"""Apply one explicitly dated C20 substitution to a selected edition."""

from pygeoid.models._low_degree import _replace_c20

from ._monthly_selection import _monthly_selection


def _monthly_replacement(
    records,
    models,
    *,
    month,
    correction_centre,
    correction_start,
    correction_end,
    correction_frame,
    correction_source,
    value,
    errors,
    normalisation,
    tide_system,
    gm,
    radius,
    correction_release,
    **selection,
):
    """Require matching pinned identity, date support and correction frame."""
    selected = dict(_monthly_selection(records, **selection)).get(month)
    if selected is None or selected not in models:
        raise ValueError("Missing selected model")
    model = models[selected]
    if (
        selected.centre != correction_centre
        or correction_start != selected.start
        or correction_end != selected.end
        or correction_start.fold
        or correction_end.fold
        or model.frame is None
        or model.frame != correction_frame
        or model.source is None
        or model.source.file != selected.filename
        or model.source.sha256 != selected.sha256
        or any("omitted" in n.lower() for n in model.source.notes)
    ):
        raise ValueError("Incompatible replacement provenance")
    return selected, _replace_c20(
        model,
        month=month,
        release=selected.release,
        correction_month=month,
        correction_release=correction_release,
        correction_source=correction_source,
        value=value,
        errors=errors,
        normalisation=normalisation,
        tide_system=tide_system,
        gm=gm,
        radius=radius,
    )
