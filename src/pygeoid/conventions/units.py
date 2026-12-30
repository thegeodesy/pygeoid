"""Units support for PyGeoid.

This module preserves Astropy units for existing callers. The Eötvös
and revolution aliases use the scales in the shared Pint registry.
Use ``from pygeoid import u`` for that registry.
"""

from typing import Any

from astropy import units as _u
from thegeodesy import u as _shared

m_per_s2 = _u.m / _u.s**2
m2_per_s2 = _u.m**2 / _u.s**2

E = Eotvos = _u.def_unit(
    ["E", "Eotvos"],
    represents=float((1 * _shared.Eotvos).m_as(_shared.s**-2)) * _u.s**-2,
    doc="Eötvös-unit for the gravity gradient.",
    prefixes=True,
)
rev = revolution = _u.def_unit(
    ["rev", "revolution"],
    represents=float((1 * _shared.rev).m_as(_shared.rad)) * _u.rad,
    doc="Revolution unit for angles.",
)

__all__ = [
    "E",
    "Eotvos",
    "m_per_s2",
    "m2_per_s2",
    "rev",
    "revolution",
]


def __getattr__(name: str) -> Any:
    """Delegate unknown public names to astropy.units."""
    try:
        return getattr(_u, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc


def __dir__() -> list[str]:
    """Show both PyGeoid-defined and Astropy unit names."""
    return sorted(set(__all__) | set(dir(_u)))
