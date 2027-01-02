"""Derived scalar grid responses and curvature of a declared residual field."""

from dataclasses import replace

import numpy as np
from scipy.sparse import diags
from thegeodesy import u
from thegeodesy.metrology import propagate
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

from ._model_pair import _align_pair
from ._radial_blocks import _radial_blocks


def _grid_norm(components):
    """Norm of measured NED vectors, retaining signed common responses."""
    unit = u.m / u.s**2
    q = tuple(c.values.to(unit) for c in components)
    x = np.stack([c.nominal.magnitude for c in q])
    length = np.hypot.reduce(x, axis=0)
    if not np.isfinite(length).all():
        raise ValueError("Unrepresentable acceleration magnitude")
    for i in np.flatnonzero(length == 0):
        if any(c[i].responses for c in q):
            raise ValueError("Uncertain zero acceleration has no norm derivative")
    derivative = np.divide(x, length, out=np.zeros_like(x), where=length != 0)
    return propagate(
        length * unit,
        *((c, diags(d, format="csr")) for c, d in zip(q, derivative, strict=True)),
    )


def _grid_curvature(
    grid,
    reference,
    *,
    reference_epoch,
    datum,
    reference_datum,
    min_degree,
    max_degree,
    gm,
    radius,
    complete,
    slab_size,
    block_size,
):
    """Evaluate the harmonic potential difference before radial synthesis."""
    if (
        not isinstance(reference_epoch, Epoch)
        or reference_epoch.shape
        or reference_epoch != grid.epoch
        or not isinstance(datum, str)
        or not datum.strip()
        or not isinstance(reference_datum, str)
        or datum != reference_datum
    ):
        raise ValueError("Explicit common epoch and potential datum required")
    left, right = _align_pair(
        grid.model,
        reference,
        min_degree=min_degree,
        max_degree=max_degree,
        gm=gm,
        radius=radius,
        complete=complete,
    )
    # Form the difference in the common expansion, not a difference of
    # already rounded curvature fields. Marginal model errors cannot supply
    # a joint coefficient covariance.
    with np.errstate(over="raise", invalid="raise"):
        residual = replace(
            left,
            name="gravitational potential residual",
            source=None,
            errors={},
            coefficients=Harmonics(
                left.coefficients.cosine - right.coefficients.cosine,
                left.coefficients.sine - right.coefficients.sine,
            ),
        )
    out = np.full(grid.mask.shape, np.nan)
    for block in _radial_blocks(
        residual,
        grid.latitude,
        grid.longitude,
        grid.height,
        ellipsoid=grid.ellipsoid,
        frame=grid.frame,
        epoch=grid.epoch,
        tide_system=grid.tide_system,
        mask=grid.mask,
        slab_size=slab_size,
        block_size=block_size,
    ):
        out.ravel()[block.ids] = block.curvature.m_as(u.E)
    if not np.isfinite(out[~grid.mask]).all():
        raise FloatingPointError("Unrepresentable curvature in Eotvos")
    return out * u.E
