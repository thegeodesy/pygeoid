"""Indexed amplitude/phase inspection with opaque records preserved."""

from ._amplitude_phase import _amplitude_phase
from ._tide_records import _tide_sections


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
