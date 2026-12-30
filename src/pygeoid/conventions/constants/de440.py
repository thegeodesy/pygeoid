"""DE440 and DE441 solar-system gravitational parameters."""

from astropy.constants import Constant as _Constant
from thegeodesy.conventions import de440 as _de440

from ._adapter import as_constant as _as_constant


class DE440(_Constant):
    default_reference = (
        "Park, R. S., Folkner, W. M., Williams, J. G., & Boggs, D. H. "
        "2021, The JPL Planetary and Lunar Ephemerides DE440 and DE441, "
        "The Astronomical Journal, 161, 105, "
        "doi:10.3847/1538-3881/abd414. "
    )
    _registry = {}
    _has_incompatible_units = set()


def _parameter(symbol, body, citation=""):
    """Keep the historical body labels and full bibliographic references."""
    definition = _de440.info(symbol)
    if definition.status == "estimated":
        citation = "Value source: estimated from DE440."

    return _as_constant(
        DE440,
        definition,
        abbrev=symbol,
        name=f"{body} gravitational mass parameter used in {definition.edition}",
        reference=DE440.default_reference + citation,
        missing="",
    )


GM_sun = _parameter("GM_sun", "Solar")
GM_mercury = _parameter(
    "GM_mercury",
    "Mercury",
    "Value source: Konopliv, A. S., Park, R. S., & Ermakov, A. I. "
    "2020, Icarus, 335, 113386.",
)
GM_venus = _parameter(
    "GM_venus",
    "Venus",
    "Value source: Konopliv, A. S., Banerdt, W. B., & Sjogren, W. L. "
    "1999, Icarus, 139, 3.",
)
GM_earth = _parameter("GM_earth", "Earth")
GM_mars_system = _parameter(
    "GM_mars_system",
    "Mars system",
    "Value source: Konopliv, A. S., Park, R. S., & Folkner, W. M. "
    "2016, Icarus, 274, 253.",
)
GM_jupiter_system = _parameter("GM_jupiter_system", "Jupiter system")
GM_saturn_system = _parameter("GM_saturn_system", "Saturn system")
GM_uranus_system = _parameter(
    "GM_uranus_system",
    "Uranus system",
    "Value source: Jacobson, R. A. 2014, The Astronomical Journal, 148, 76.",
)
GM_neptune_system = _parameter(
    "GM_neptune_system",
    "Neptune system",
    "Value source: Jacobson, R. A. 2009, The Astronomical Journal, 137, 4322.",
)
GM_pluto_system = _parameter(
    "GM_pluto_system",
    "Pluto system",
    "Value source: Brozovic, M., Showalter, M. R., Jacobson, R. A., "
    "& Buie, M. W. 2015, Icarus, 246, 317.",
)
GM_moon = _parameter("GM_moon", "Moon")
GM_ceres = _parameter(
    "GM_ceres",
    "Ceres",
    "Value sources: Park, R. S., Konopliv, A. S., Bills, B. G., "
    "et al. 2016, Nature, 537, 515. "
    "Konopliv, A. S., Park, R. S., Vaughan, A. T., et al. "
    "2018, Icarus, 299, 411. "
    "Park, R. S., Vaughan, A. T., Konopliv, A. S., et al. "
    "2019, Icarus, 319, 812. "
    "Park, R. S., Konopliv, A. S., Ermakov, A. I., et al. "
    "2020a, Nature Astronomy, 4, 748.",
)
GM_vesta = _parameter(
    "GM_vesta",
    "Vesta",
    "Value sources: Konopliv, A. S., Asmar, S. W., Park, R. S., "
    "et al. 2014, Icarus, 240, 103. "
    "Park, R. S., Konopliv, A. S., Asmar, S. W., et al. "
    "2014, Icarus, 240, 118.",
)


__all__ = (
    "GM_sun",
    "GM_mercury",
    "GM_venus",
    "GM_earth",
    "GM_mars_system",
    "GM_jupiter_system",
    "GM_saturn_system",
    "GM_uranus_system",
    "GM_neptune_system",
    "GM_pluto_system",
    "GM_moon",
    "GM_ceres",
    "GM_vesta",
)
