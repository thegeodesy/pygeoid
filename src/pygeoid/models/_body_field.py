"""External gravity field on an explicitly specified non-Earth body."""

from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Site
from thegeodesy.gravity import sample_harmonics

from ._body_coordinates import _body_coordinates


def _body_field(model, *, block_size, **coordinates):
    """Return coordinates, spin evidence and gravitational samples only."""
    if model.body == "Earth":
        raise ValueError("Require non-Earth field")
    ids, positions, spin, magnitude = _body_coordinates(model, **coordinates)
    sites = FieldSites(
        {key: Site(key, pos) for key, pos in zip(ids, positions, strict=True)}
    )
    result = sample_harmonics(
        model.coefficients,
        sites,
        body=model.body,
        gm=model.gm,
        reference_radius=model.radius,
        block_size=block_size,
    )
    return sites, spin, magnitude, result
