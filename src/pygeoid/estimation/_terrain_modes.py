"""Propagate labelled shared height/density slab responses."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._gravity import _ids

from ._slab_responses import _real, _slab_responses


def _terrain_modes(
    ids,
    height,
    *,
    density_contrast,
    gravitational_constant,
    height_modes,
    density_modes,
    covariance,
    source_ids,
    missing,
    restore,
):
    """Each mode maps source identity to (site IDs, signed perturbations)."""
    ids = _ids(ids)
    sources = _ids(source_ids)
    if (
        height.shape != (len(ids),)
        or _real(density_contrast, u.kg / u.m**3).shape not in ((), height.shape)
        or set(height_modes) | set(density_modes) != set(sources)
    ):
        raise ValueError("Invalid shared mode identities")

    def match(modes):
        out = {}
        for key, (labels, values) in modes.items():
            if _ids(labels) != ids or values.shape != (len(ids),):
                raise ValueError("Mismatched source site IDs")
            out[key] = values
        return out

    h = match(height_modes)
    d = match(density_modes)
    # density_contrast is the explicitly selected local slope, including
    # the caller's chosen one-sided slope at sea level.
    existing = {
        k: (1 if restore else -1)
        * 2
        * np.pi
        * gravitational_constant
        * density_contrast
        * v
        for k, v in h.items()
    }
    response = _slab_responses(
        height,
        gravitational_constant=gravitational_constant,
        density_responses=d,
        existing=existing,
        missing=missing,
        restore=restore,
    )
    cov = np.asarray(covariance)
    if (
        hasattr(covariance, "units")
        or np.ma.is_masked(covariance)
        or cov.dtype.kind not in "fiu"
        or cov.shape != (len(sources), len(sources))
        or not np.isfinite(cov).all()
        or not np.array_equal(cov, cov.T)
        or np.any(np.diag(cov) < 0)
    ):
        raise ValueError("Invalid shared source covariance")
    r = np.column_stack([magnitude_in(response[k], u.m / u.s**2) for k in sources])
    # A covariance factor keeps variances non-negative for shared modes.
    # Scale the eigensolver tolerance with the matrix, including tiny inputs.
    eigenvalues, basis = np.linalg.eigh(cov.astype(float))
    bound = np.finfo(float).eps * len(sources) * eigenvalues[-1]
    if eigenvalues[0] < -bound:
        raise ValueError("Expected a positive semidefinite covariance")
    with np.errstate(over="raise", invalid="raise"):
        projected = (r @ basis) * np.sqrt(np.maximum(eigenvalues, 0))
        variance = np.sum(projected**2, axis=1)
    return ids, sources, response, np.where(missing, np.nan, variance) * u.m**2 / u.s**4
