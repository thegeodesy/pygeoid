"""Propagate labelled shared height/density slab responses."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from pygeoid.models._gravity import _ids

from ._slab_responses import _real, _slab_responses
from ._spectrum_responses import _source_factor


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
    pairs=None,
):
    """Each mode maps source identity to (site IDs, signed perturbations).

    Optional ordered pairs append (pair labels, covariance) to the result.
    Only requested entries are calculated; missing pairs yield NaN.
    """
    ids = _ids(ids)
    sources = _ids(source_ids)
    slope = _real(density_contrast, u.kg / u.m**3)
    if (
        height.shape != (len(ids),)
        or slope.shape not in ((), height.shape)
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
    # Normalise before factoring so a large variance cannot hide an
    # invalid covariance among smaller sources.
    scale, factor = _source_factor(cov.astype(float))
    mask = np.asarray(missing)
    if not np.isfinite(np.broadcast_to(slope, height.shape)[~mask]).all():
        raise ValueError("Unsupported density slope")
    with np.errstate(over="raise", invalid="raise"):
        projected = (r * scale) @ factor
        variance = np.sum(projected**2, axis=1)
    unit = u.m**2 / u.s**4
    result = ids, sources, response, np.where(mask, np.nan, variance) * unit
    if pairs is None:
        return result
    pairs = tuple(pairs)
    if any(isinstance(pair, str) for pair in pairs):
        raise ValueError("Expected explicit covariance pairs")
    labels = tuple(tuple(pair) for pair in pairs)
    index = {key: i for i, key in enumerate(ids)}
    if any(len(p) != 2 or any(k not in index for k in p) for p in labels):
        raise ValueError("Unknown or invalid covariance pair")
    values = []
    for a, b in labels:
        i, j = index[a], index[b]
        values.append(
            np.nan if mask[i] or mask[j] else np.dot(projected[i], projected[j])
        )
    return (*result, (labels, np.array(values) * unit))
