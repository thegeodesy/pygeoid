"""Indexed amplitude/phase inspection with opaque records preserved."""

from typing import NamedTuple

from ._amplitude_phase import _amplitude_phase
from ._tide_records import _tide_records, _tide_sections


def _polar_records(index, *, amplitude_unit, phase_unit):
    """Keep explicit original units; no physical conversion is performed."""
    if any(
        not isinstance(x, str) or not x.strip() for x in (amplitude_unit, phase_unit)
    ):
        raise ValueError("Missing source unit declaration")
    header, ap, opaque = _tide_sections(index, ("oap", "aap", "cap"))
    return (
        header,
        _amplitude_phase(ap, errors=header["errors"], max_degree=header["degree"]),
        opaque,
        (amplitude_unit, phase_unit),
    )


class _TideInspection(NamedTuple):
    header: dict
    cs: dict
    amplitude_phase: dict
    opaque: tuple
    units: tuple[str, str]
    source: tuple[str, str, str | None]


def _combined_tide_records(index, *, amplitude_unit, phase_unit):
    """Inspect both representations on one selected record index.

    Keep each family's original keys, including the representation
    keyword, signed Doodson lexeme and direction. The caller supplies
    original amplitude/phase unit evidence; no units or conversion of
    C/S are inferred. Opaque rows are those not interpreted by either
    parser, identified by original physical ordinal, not their text.
    """
    header, cs, cs_opaque = _tide_records(index)
    _, ap, ap_opaque, units = _polar_records(
        index, amplitude_unit=amplitude_unit, phase_unit=phase_unit
    )
    ap_ordinals = {ordinal for ordinal, _ in ap_opaque}
    opaque = tuple(
        (ordinal, record) for ordinal, record in cs_opaque if ordinal in ap_ordinals
    )
    return _TideInspection(
        header,
        cs,
        ap,
        opaque,
        units,
        (index.source_digest, index.content_digest, index.member),
    )
