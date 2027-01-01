"""External gravity field on an explicitly specified non-Earth body."""

from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Site
from thegeodesy.gravity import centrifugal, sample_harmonics

from ._body_coordinates import _body_coordinates


def _body_field(model, *, block_size, observables=(), **coordinates):
    """Return coordinates, spin evidence and gravitational samples.

    With explicitly requested observables append a mapping of labelled SI
    samples. Gravitational and centrifugal potentials are separate; total
    gravity is the magnitude of their combined gradient, and radial_inward
    is its signed inward geocentric component. Spin retains its signed
    direction; centrifugal calculations use only the nonnegative speed.
    """
    if isinstance(observables, (str, bytes, set, frozenset, dict)):
        raise ValueError("Expected ordered observable names")
    requested = tuple(observables)
    allowed = (
        "gravitational_potential",
        "centrifugal_potential",
        "total_gravity",
        "radial_inward",
    )
    if len(set(requested)) != len(requested) or any(
        k not in allowed for k in requested
    ):
        raise ValueError("Unsupported planetary observable")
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
    if not requested:
        return sites, spin, magnitude, result
    samples = {}
    if "gravitational_potential" in requested:
        samples["gravitational_potential"] = result.field.samples.rows
    if "centrifugal_potential" in requested:
        rotation = centrifugal(sites, magnitude, body=model.body)
        samples["centrifugal_potential"] = rotation.samples.rows
    if "total_gravity" in requested or "radial_inward" in requested:
        total = sample_harmonics(
            model.coefficients,
            sites,
            body=model.body,
            gm=model.gm,
            reference_radius=model.radius,
            omega=magnitude,
            block_size=block_size,
        )
        samples["total_gravity"] = total.magnitude
        samples["radial_inward"] = total.inward
    return sites, spin, magnitude, result, {key: samples[key] for key in requested}
