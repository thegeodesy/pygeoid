"""Explicit evaluation heights for labelled gravitational grid channels."""

from collections.abc import Mapping
from typing import NamedTuple

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import Quantity
from thegeodesy.referencing.heights import Height, VerticalReference

from ._evaluation_surface import _evaluation_surface, _EvaluationSurface, _magnitudes
from ._model import GravityModel
from ._site_field import _site_field

_POTENTIAL = u.m**2 / u.s**2
_ACCELERATION = u.m / u.s**2
_UNITS = {
    "potential": _POTENTIAL,
    "inward": _ACCELERATION,
    "magnitude": _ACCELERATION,
    "gradient_x": _ACCELERATION,
    "gradient_y": _ACCELERATION,
    "gradient_z": _ACCELERATION,
}


class _SphericalGridChannel(NamedTuple):
    surface: _EvaluationSurface
    samples: ObservationVector


def _spherical_grid(
    model,
    latitude,
    longitude,
    *,
    sphere_radius,
    heights,
    ellipsoid,
    reference,
    frame,
    epoch,
    tide_system,
    mask,
    block_size=64,
):
    """Evaluate gravitational channels on independently declared surfaces.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Ordered geodetic axes, east-positive longitude in angular units.
    sphere_radius : pint.Quantity
        Explicit positive scalar base sphere radius, independent of the
        model's harmonic expansion radius and the labelling ellipsoid.
    heights : mapping
        Ordered requested channels and their evaluation heights. Each
        plain scalar length is a signed radial offset from sphere_radius;
        a Height instead declares an ellipsoidal height (scalar or
        row-major vector) in reference. No default height is inferred.
        Channels are potential, inward (signed geocentric inward),
        magnitude, and gradient_x, gradient_y, gradient_z (signed
        Cartesian derivatives of potential in the model frame).
    ellipsoid, reference, frame, epoch
        Declared geodetic labelling geometry, ellipsoidal height reference,
        body-fixed frame and scalar epoch.
    tide_system : str
        Known permanent tide convention, shared by model and reference.
    mask : array-like of bool
        Missing flags with latitude-by-longitude shape.
    block_size : int, optional
        Maximum number of paired evaluations per harmonic block.

    Returns
    -------
    dict
        Each channel retains its own effective surface, original geodetic
        axes, actual geocentric coordinates and row-major samples.
        Potential is in m²/s²; acceleration is in m/s². Masked rows are
        placeholders, not inferred values. No rotation, normal-field
        subtraction or service-dependent convention is applied.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing import Epoch
    >>> from thegeodesy.referencing.heights import VerticalReference
    >>> from pygeoid.models import GlobalGravityModel
    >>> model = GlobalGravityModel(
    ...     name="Sphere", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m, coefficients=Harmonics([1], [0]))
    >>> grid = _spherical_grid(
    ...     model, [0]*u.deg, [0]*u.deg, sphere_radius=3*u.m,
    ...     heights={"potential": 1*u.m, "inward": -1*u.m},
    ...     ellipsoid=Ellipsoid("Sphere", "Earth", 2*u.m, 0),
    ...     reference=VerticalReference("ellipsoidal", "F", "zero-tide"),
    ...     frame="F", epoch=Epoch(2451545, scale="tt"),
    ...     tide_system="zero-tide", mask=[[False]])
    >>> grid["potential"].samples.values.nominal.magnitude.tolist()
    [1.0]
    >>> grid["inward"].samples.values.nominal.magnitude.tolist()
    [1.0]
    """
    radius = float(_magnitudes(sphere_radius, u.m, 0))
    if (
        radius <= 0
        or not isinstance(heights, Mapping)
        or not heights
        or any(key not in _UNITS for key in heights)
        or not isinstance(model, GravityModel)
        or not isinstance(ellipsoid, Ellipsoid)
        or not isinstance(reference, VerticalReference)
        or model.body != ellipsoid.body
        or model.frame is None
        or model.frame != frame
        or tide_system not in ("zero-tide", "mean-tide", "tide-free")
        or tide_system != model.tide_system
        or tide_system != reference.tide
        or type(block_size) is not int
        or block_size <= 0
    ):
        raise ValueError("Invalid grid channels or physical convention")

    y = _magnitudes(latitude, u.rad, 1)
    x = _magnitudes(longitude, u.rad, 1)
    ids = tuple(map(str, range(len(y) * len(x))))
    result = {}
    for key, height in heights.items():
        if isinstance(height, Height):
            selection = dict(surface="ellipsoid", height=height)
        else:
            offset = float(_magnitudes(height, u.m, 0))
            selection = dict(surface="sphere", radius=(radius + offset) * u.m)
        surface = _evaluation_surface(
            latitude,
            longitude,
            ids=ids,
            ellipsoid=ellipsoid,
            reference=reference,
            frame=frame,
            epoch=epoch,
            mask=mask,
            **selection,
        )
        unit = _UNITS[key]
        active = {}
        if surface.sites is not None:
            sample, _ = _site_field(
                model,
                surface.sites,
                tide_system=tide_system,
                mask=[False] * len(surface.sites.ids),
                block_size=block_size,
            )
            if key == "potential":
                column = sample.field.samples.rows
            elif key in ("inward", "magnitude"):
                column = getattr(sample, key)
            else:
                column = sample.field.gradient.components["xyz".index(key[-1])]
            active = dict(zip(column.ids, column.values.to(unit), strict=True))
        zero = Quantity.exact(0 * unit)
        values = Quantity.stack(active.get(i, zero) for i in ids)
        result[key] = _SphericalGridChannel(
            surface, ObservationVector(ids, values, surface.mask)
        )
    return result
