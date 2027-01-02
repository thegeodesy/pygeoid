"""Bind an existing point table to a declared command reference."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import GRS80, WGS84
from thegeodesy.referencing import Epoch

from ._point_layout import PointTable
from ._point_sites import _point_sites
from ._site_config import _ReferenceConfig, _SiteConfig


@dataclass(frozen=True, slots=True)
class _CommandSites:
    """Preserve a point table and its ordered evaluation metadata."""

    table: PointTable
    mask: tuple[bool, ...]
    pole_longitudes: Mapping
    tide_system: str
    effective_heights: tuple[float, ...]

    @property
    def sites(self) -> FieldSites:
        return self.table.sites


def _ordered_mask(ids, mask):
    if mask is None:
        return (False,) * len(ids)
    if isinstance(mask, Mapping):
        if set(mask) != set(ids):
            raise ValueError("Mask must name exactly the original evaluation IDs")
        mask = tuple(mask[key] for key in ids)
    if isinstance(mask, Set) or np.ma.is_masked(mask):
        raise ValueError("Expected explicit ordered Boolean mask")
    flags = np.asarray(mask)
    if flags.dtype != bool or flags.shape != (len(ids),):
        raise ValueError("Expected explicit ordered Boolean mask")
    return tuple(bool(flag) for flag in flags)


def _point_command_sites(table, config, *, mask=None):
    """Bind an already decoded point table to a site request.

    Parameters
    ----------
    table : PointTable
        Existing ordered source rows and labelled sites. Angles are
        decoded degrees, explicit ellipsoidal heights are metres and
        omitted heights remain None. IDs are original physical line
        numbers, independent of station identifiers.
    config : _SiteConfig
        Parsed site request with an explicit WGS84 or GRS80 reference,
        frame, epoch and tide convention. The declared missing height,
        in config.height_unit, applies only to omitted table heights.
        Existing decoded coordinates are never converted a second time.
    mask : mapping of str to bool or array-like of bool or None, optional
        Boolean exclusion flags, keyed by all evaluation IDs or in table
        order. None follows the existing command's all-unmasked policy.
        Masked positions and their polar meridians are not removed.

    Returns
    -------
    _CommandSites
        Original PointTable and FieldSites (not copies or reordered),
        ordered mask, explicit pole meridians in degrees within
        [-180, 180), declared tide convention and effective heights in
        metres. Original longitudes, station labels and missing heights
        remain available in table.rows.

    Notes
    -----
    The table has already been decoded; parser-specific roles, delimiters
    and angle units do not reinterpret it. This also permits an assembled
    table with explicit and omitted heights under an explicit fallback.
    Duplicate-ID and longitude policies still apply. The existing point
    geometry helper verifies labelled nominal positions against the
    reference and effective heights. The original position objects,
    including any uncertainty, are retained. There is no frame, epoch,
    tide, height-datum or rotation correction and no model or file I/O.

    Examples
    --------
    >>> from io import StringIO
    >>> from pathlib import Path
    >>> table = PointTable.from_stream(
    ...     StringIO("001 350 90\\n"), roles=("id", "longitude", "latitude"),
    ...     angle_unit=u.deg, height_unit=u.m, delimiter="whitespace",
    ...     longitude_bounds=(0, 360), duplicate_ids="allow",
    ...     ellipsoid=WGS84.surface, frame="F", epoch=Epoch(2451545, scale="tt"),
    ...     missing_height=0*u.m, max_rows=2, line_limit=100)
    >>> config = _SiteConfig(
    ...     Path("model"), None, None, 0, Path("sites"),
    ...     ("id", "longitude", "latitude"), "deg", "m", 0, "whitespace",
    ...     (0, 360), "allow", ("potential",), "m^2/s^2", None, Path("out"),
    ...     reference=_ReferenceConfig("WGS84", "F", 2451545, "tt", "zero-tide"))
    >>> result = _point_command_sites(table, config, mask={"1": True})
    >>> result.sites.ids, result.mask
    (('1',), (True,))
    >>> float(result.pole_longitudes["1"].m_as(u.deg))
    -10.0
    """
    if not isinstance(table, PointTable) or not isinstance(config, _SiteConfig):
        raise TypeError("Expected PointTable and site configuration")
    ref = config.reference
    if not isinstance(ref, _ReferenceConfig):
        raise ValueError("An explicit reference table is required")
    ellipsoids = {"WGS84": WGS84.surface, "GRS80": GRS80.surface}
    heights = {"m": u.m, "km": u.km}
    if (
        ref.ellipsoid not in ellipsoids
        or config.height_unit not in heights
        or ref.tide_system not in ("zero-tide", "mean-tide", "tide-free")
        or config.duplicate_ids not in ("allow", "reject")
    ):
        raise ValueError("Unsupported reference or point policy")
    ellipsoid = ellipsoids[ref.ellipsoid]
    epoch = Epoch(ref.epoch_jd, scale=ref.epoch_scale)
    west, east = config.longitude_bounds
    if not np.isfinite([west, east]).all() or not 0 < east - west <= 360:
        raise ValueError("Invalid longitude bounds in degrees")
    ids = table.sites.ids
    flags = _ordered_mask(ids, mask)
    seen = set()
    for row in table.rows:
        if (
            type(row.row) is not int
            or row.row <= 0
            or not np.isfinite([row.latitude, row.longitude]).all()
            or not -90 <= row.latitude <= 90
            or not west <= row.longitude <= east
            or row.height is not None
            and not np.isfinite(row.height)
        ):
            raise ValueError("Invalid point coordinates or source row identity")
        if row.identifier is not None:
            if row.identifier in seen and config.duplicate_ids == "reject":
                raise ValueError("Duplicate station identifier under request policy")
            seen.add(row.identifier)

    fallback = (
        None
        if config.missing_height is None
        else (config.missing_height * heights[config.height_unit])
    )
    _, expected = _point_sites(
        table.rows,
        ellipsoid=ellipsoid,
        frame=ref.frame,
        epoch=epoch,
        missing_height=fallback,
    )
    for key in ids:
        actual, wanted = table.sites.points[key], expected.points[key]
        position, check = actual.position, wanted.position
        if (
            actual.id != wanted.id
            or position.ellipsoid != ellipsoid
            or position.frame != ref.frame
            or not isinstance(position.epoch, Epoch)
            or position.epoch.scale != epoch.scale
            or position.epoch != epoch
        ):
            raise ValueError(
                f"Point reference or station identity disagrees at ID {key}"
            )
        xyz = position.xyz.nominal.m_as(u.m)
        expected_xyz = check.xyz.nominal.m_as(u.m)
        # Permit only floating-point coordinate rounding at the terrestrial
        # radius, not a geodetic position or height adjustment.
        tolerance = 8 * np.finfo(float).eps * max(1.0, np.max(np.abs(expected_xyz)))
        if not np.isfinite(xyz).all() or not np.allclose(
            xyz, expected_xyz, rtol=0, atol=tolerance
        ):
            raise ValueError(
                f"Point geometry or effective height disagrees at ID {key}"
            )

    pole_longitudes = {
        key: ((row.longitude + 180) % 360 - 180) * u.deg
        for row, key in zip(table.rows, ids, strict=True)
        if abs(row.latitude) == 90
    }
    effective = tuple(
        float(fallback.m_as(u.m)) if row.height is None else float(row.height)
        for row in table.rows
    )
    return _CommandSites(
        table, flags, MappingProxyType(pole_longitudes), ref.tide_system, effective
    )
