"""Express released constant definitions in the historical Astropy classes."""

from thegeodesy import u
from thegeodesy.conventions.constants import ConstantInfo

from pygeoid.conventions import units

# Match exact units. Dimensionality alone cannot distinguish an angle
# from a ratio, or select the published scale of a gravitational parameter.
_UNITS = {
    u.dimensionless: units.dimensionless_unscaled,
    u.rev: units.rev,
    u.rev / u.day: units.rev / units.day,
    u.arcsec: units.arcsec,
    u.s: units.s,
    u.m: units.m,
    u.m / u.s: units.m / units.s,
    u.m / u.s**2: units.m_per_s2,
    u.m**2 / u.s**2: units.m2_per_s2,
    u.m**3 / u.s**2: units.m**3 / units.s**2,
    u.km**3 / u.s**2: units.km**3 / units.s**2,
    u.m**3 / (u.kg * u.s**2): units.m**3 / (units.kg * units.s**2),
}


def as_constant(cls, definition: ConstantInfo, *, abbrev, name, reference, missing):
    """Keep the Astropy labels and map the catalogue's missing uncertainty."""
    uncertainty = definition.standard_uncertainty
    if uncertainty is None:
        uncertainty = missing
    elif uncertainty:
        # PyGeoid reports non-zero uncertainties as plain floats.
        uncertainty = float(uncertainty)

    return cls(
        abbrev=abbrev,
        name=name,
        value=definition.value,
        unit=_UNITS[definition.unit],
        uncertainty=uncertainty,
        reference=reference,
        system="si",
    )
