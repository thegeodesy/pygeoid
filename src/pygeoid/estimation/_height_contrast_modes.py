"""Signed source responses of matched raster and harmonic relief."""

from collections.abc import Mapping

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import Quantity, Source, magnitude_in

from pygeoid.models._gravity import _ids
from pygeoid.models._harmonic_heights import _ReliefBlock
from pygeoid.models._height_comparison import (
    _block_samples,
    _height_comparison,
    _samples,
    _validate_convention,
)


def _with_modes(samples, modes):
    ids, _, _, observed = _samples(samples)
    mask = np.asarray(observed.mask)
    responses = {}
    for source, (labels, values) in modes.items():
        if np.ma.is_masked(labels):
            raise ValueError("Expected explicit response sample identities")
        labels = _ids(labels)
        if set(labels) != set(ids):
            raise ValueError("Mismatched response sample identities")
        if source in observed.values.responses:
            raise ValueError("Response source already present in nominal measurement")
        raw = magnitude_in(values, u.m)
        if (
            np.ma.isMaskedArray(raw)
            or np.asarray(raw).dtype.kind not in "fiu"
            or np.shape(raw) != (len(labels),)
        ):
            raise ValueError("Expected real labelled height responses")
        index = {key: i for i, key in enumerate(labels)}
        aligned = np.asarray(raw, dtype=float)[[index[key] for key in ids]]
        if not np.isfinite(aligned[~mask]).all():
            raise ValueError("Nonfinite active height response")
        responses[source] = np.where(mask, 0, aligned)[:, None]
    perturbation = Quantity.from_responses(np.zeros(len(ids)) * u.m, responses)
    return samples._replace(height=observed.values + perturbation)


def _height_contrast_modes(
    terrain,
    harmonic,
    *,
    terrain_modes,
    harmonic_modes,
    terrain_convention,
    harmonic_convention,
    terrain_source,
    harmonic_source,
):
    """Propagate signed calibration responses through matched height contrasts.

    Parameters
    ----------
    terrain, harmonic : _PairedHeights or _ReliefBlock
        Nominal labelled height samples, as for the existing height
        comparison. Only the harmonic operand may be a relief block.
        Retain its original explicit missing mask.
    terrain_modes, harmonic_modes : mapping of Source to tuple
        Each value is (sample IDs, signed length response vector) for
        one scalar source direction. Supply the same nonempty set of
        metrology Source identities for each operand; use explicit
        zero vectors for absent effects. Responses apply at the
        corresponding nominal sites and inherit their respective
        masks. Interpolate the raster mode fields at the same sites as
        the raster heights, and synthesise harmonic modes in the
        same angular convention as the nominal harmonic heights.
        Known directions include standard uncertainty; unknown
        directions carry unscaled derivatives. Do not repeat a
        source already included in a nominal measured Quantity.
    terrain_convention, harmonic_convention : _HeightConvention
        Identical explicit reference frame, height datum and tide,
        ellipsoid/body, latitude kind, surface policy and epoch.
    terrain_source, harmonic_source : str or ModelSource
        Provenance of the respective nominal height products.

    Returns
    -------
    _HeightComparison
        Both measured height vectors in terrain sample order, and
        terrain minus harmonic residuals with signed metrology source
        responses in metres. The residual mask is the union of both
        masks. Covariance of active residuals is available through
        their measured Quantity in squared metres.

    Notes
    -----
    All alignment and physical convention checks use the existing
    height comparison, including coordinate agreement and equivalent
    meridians. Source keys, not their display names, denote shared
    calibration directions. Signed responses are subtracted before
    computing covariance, so an exactly common response cancels even
    for an unknown source. Missing sites are not physical zero
    heights or zero uncertainties. Other measurement responses, where
    supplied, are retained. No resampling, datum shift, independent
    per-node error inference or dense sample covariance is performed.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.referencing.heights import VerticalReference
    >>> from pygeoid.models._height_comparison import _HeightConvention, _PairedHeights
    >>> c = _HeightConvention(Ellipsoid("sphere", "Earth", 2*u.m, 0),
    ...     VerticalReference("orthometric", "datum", "zero-tide"),
    ...     "F", "geodetic", "signed")
    >>> a = _PairedHeights(("p",), [0]*u.deg, [0]*u.deg, [4]*u.m, [False])
    >>> b = a._replace(height=[3]*u.m)
    >>> shared = Source("calibration", False)
    >>> modes = {shared: (("p",), [2]*u.m)}
    >>> r = _height_contrast_modes(a, b, terrain_modes=modes,
    ...     harmonic_modes=modes, terrain_convention=c, harmonic_convention=c,
    ...     terrain_source="terrain", harmonic_source="relief")
    >>> r.residual.active.values.covariance(r.residual.active.values).m_as(u.m**2)
    array([[0.]])
    """
    if (
        not isinstance(terrain_modes, Mapping)
        or not isinstance(harmonic_modes, Mapping)
        or not terrain_modes
        or set(terrain_modes) != set(harmonic_modes)
        or any(not isinstance(key, Source) for key in terrain_modes)
    ):
        raise ValueError("Expected an explicit common set of metrology sources")
    terrain = _with_modes(terrain, terrain_modes)
    if isinstance(harmonic, _ReliefBlock):
        _validate_convention(harmonic_convention)
        measured = _with_modes(
            _block_samples(harmonic, harmonic_convention), harmonic_modes
        )
        harmonic = harmonic._replace(height=measured.height)
    else:
        harmonic = _with_modes(harmonic, harmonic_modes)
    return _height_comparison(
        terrain,
        harmonic,
        terrain_convention=terrain_convention,
        harmonic_convention=harmonic_convention,
        terrain_source=terrain_source,
        harmonic_source=harmonic_source,
    )
