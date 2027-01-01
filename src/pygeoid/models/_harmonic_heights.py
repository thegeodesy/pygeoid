"""Paired unweighted angular synthesis with explicit height units."""

from thegeodesy import u

from ._surface_samples import _surface_samples


def _harmonic_heights(
    coefficients, latitude, longitude, *, unit, ids, missing, block_size
):
    """Return labelled metre heights, without any gravitational scaling."""
    ids, values, mask, _ = _surface_samples(
        coefficients, latitude, longitude, unit, u.m, ids, missing, block_size
    )
    return ids, values, mask
