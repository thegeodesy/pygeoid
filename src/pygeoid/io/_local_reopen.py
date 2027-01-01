"""Replay the exact recorded coefficient source at an explicit local path."""

from dataclasses import replace

from pygeoid.models import GlobalGravityModel, ModelSource

from ._icgem import read_icgem


def _local_reopen(source, path, *, frame, zero_degrees):
    """Decode the verified snapshot and compare all recorded source notes."""
    if not isinstance(source, ModelSource):
        raise TypeError("Expected ModelSource")
    model = read_icgem(
        path, member=source.member, frame=frame, zero_degrees=zero_degrees
    )
    return _match_source(model, source)


def _match_source(model, source):
    if replace(model.source, file=source.file) != source:
        raise ValueError("Recorded source identity or decoding notes mismatch")
    return replace(model, source=source)


def _reopen_selection(
    selection,
    source,
    path,
    *,
    url,
    edition,
    terms,
    frame,
    zero_degrees,
    name,
    body,
    degree,
    tide_system,
):
    """Replay a saved selection against independently supplied expectations.

    The listing label need not equal the scientific header name. The original
    source is required, not reconstructed from the relocated path.
    """
    from numbers import Integral

    from ._listed_model import GlobalModelSelection, _catalogue_notes

    if not isinstance(selection, GlobalModelSelection):
        raise TypeError("Expected GlobalModelSelection")
    if not isinstance(source, ModelSource):
        raise TypeError("Expected ModelSource")
    dataset = selection.dataset
    if (dataset.file.url, dataset.file.edition, dataset.terms) != (url, edition, terms):
        raise ValueError("Catalogue metadata mismatch")
    if (dataset.file.sha256, selection.member) != (source.sha256, source.member):
        raise ValueError("Catalogue source mismatch")
    if not isinstance(degree, Integral) or isinstance(degree, bool) or degree < 0:
        raise ValueError("Expected an integer degree")
    dataset.verify_local(path)
    model = GlobalGravityModel.from_file(
        path, member=source.member, frame=frame, zero_degrees=zero_degrees
    )
    # Sources from selection.open carry attribution in addition to the
    # decoding notes. Accept only the exact notes for this selection.
    if source.notes != model.source.notes:
        notes = (*model.source.notes, *_catalogue_notes(selection))
        model = replace(model, source=replace(model.source, notes=notes))
    model = _match_source(model, source)
    if (model.name, model.body, model.degree, model.tide_system) != (
        name,
        body,
        degree,
        tide_system,
    ):
        raise ValueError("Pinned scientific header mismatch")
    return model
