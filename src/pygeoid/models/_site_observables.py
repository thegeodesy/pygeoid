"""Local observables at the same labelled, explicitly chosen sites."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, VectorSamples
from thegeodesy.metrology import Quantity

from ._local_acceleration import _project_acceleration
from ._model import GravityModel
from ._site_field import _site_field


def _site_observables(
    model,
    sites,
    *,
    omega,
    tide_system,
    mask,
    pole_longitudes,
    block_size=64,
    measured=False,
):
    """Return gravitational potential and gravitational/centrifugal/total NED."""
    sample, missing = _site_field(
        model, sites, tide_system=tide_system, mask=mask, block_size=block_size
    )
    rows = _project_acceleration(
        sample,
        missing,
        sites,
        omega=0 * u.rad / u.s if omega is None else omega,
        body=model.body,
        pole_longitudes=pole_longitudes,
        measured=measured,
    )
    return sample.field.samples.rows, rows, missing


class _SiteEvaluation(NamedTuple):
    model: GravityModel
    sites: FieldSites
    gravitational_potential: ObservationVector
    gravitational_acceleration: VectorSamples
    centrifugal_acceleration: VectorSamples
    total_acceleration: VectorSamples
    omega: u.Quantity | Quantity | None
    pole_longitudes: Mapping[str, u.Quantity]

    @property
    def ids(self):
        return self.gravitational_potential.ids

    @property
    def mask(self):
        return self.gravitational_potential.mask


def _evaluate_sites(
    model, sites, *, omega, tide_system, mask, pole_longitudes, block_size
):
    """Wrap the existing observables in labelled field components."""
    if not isinstance(sites, FieldSites):
        raise TypeError("Expected FieldSites")
    if (
        not isinstance(pole_longitudes, Mapping)
        or set(pole_longitudes) - set(sites.ids)
        or any(x is None for x in pole_longitudes.values())
    ):
        raise ValueError("Expected pole longitudes keyed by evaluation identity")
    if tide_system not in ("zero-tide", "mean-tide", "tide-free"):
        raise ValueError("Specify a known permanent tide convention")
    potential, rows, missing = _site_observables(
        model,
        sites,
        omega=omega,
        tide_system=tide_system,
        mask=mask,
        pole_longitudes=pole_longitudes,
        block_size=block_size,
        measured=True,
    )
    ids = potential.ids

    def acceleration(column):
        components = tuple(
            ObservationVector(
                ids, Quantity.stack(row[column][axis] for row in rows), missing
            )
            for axis in range(3)
        )
        return VectorSamples(sites, components, "NED")

    return _SiteEvaluation(
        model,
        sites,
        potential,
        acceleration(2),
        acceleration(3),
        acceleration(4),
        None if omega is None else omega.to(u.rad / u.s),
        MappingProxyType(
            {key: angle.to(u.rad) for key, angle in pole_longitudes.items()}
        ),
    )
