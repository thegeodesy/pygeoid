"""Local observables at the same labelled, explicitly chosen sites."""

from thegeodesy import u

from ._local_acceleration import _project_acceleration
from ._site_field import _site_field


def _site_observables(
    model, sites, *, omega, tide_system, mask, pole_longitudes, block_size=64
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
    )
    return sample.field.samples.rows, rows, missing
