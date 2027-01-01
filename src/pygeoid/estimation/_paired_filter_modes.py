"""Paired filtering with signed shared-source spectral uncertainty."""

from collections.abc import Mapping, Set
from dataclasses import replace
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from thegeodesy.numerics import Harmonics

from pygeoid.models._degree_filter import _filtered_difference
from pygeoid.models._model import GravityModel

from ._degree_responses import SpectralUncertainty


class _PairedFilterModes(NamedTuple):
    mode: str
    residual: GravityModel
    responses: Mapping[str, Harmonics]
    mode_ids: tuple[str, ...]
    formal: dict | None
    calibrated: dict | None


def _paired_filter_modes(
    left,
    right,
    *,
    filters,
    right_filters=None,
    mode,
    paired_modes,
    mode_ids,
    complete,
    formal=None,
    calibrated=None,
):
    """Compare aligned filtered fields and propagate signed common modes.

    Inputs are already aligned complete canonical models, with an explicit
    retained degree band. Each filter is an ordered (degrees, factors) pair;
    choose mode='residual' for common filters after subtraction, or
    mode='separate' with two explicit filter sequences before subtraction.
    Paired modes map each source ID to signed left and right Harmonics on
    the same support (explicit zeros for absent effects). mode_ids gives
    the source covariance matrix order independently of mapping order.

    Supply formal and/or calibrated source covariance in squared
    dimensionless source amplitudes; neither is inferred from model
    marginal errors. Return the residual field, signed filtered residual
    modes, source IDs and separate dimensionless degree and cumulative
    spectral responses/covariances, with undefined norm derivatives kept
    explicit. A missing covariance assumption remains None. No rescaling,
    tide alignment, implicit independence or filter-provider inference.
    """
    if isinstance(mode_ids, (str, bytes, Mapping, Set)):
        raise ValueError("Expected ordered source mode identities")
    ids = tuple(mode_ids)
    if (
        not ids
        or any(not isinstance(i, str) or not i.strip() for i in ids)
        or len(set(ids)) != len(ids)
        or not isinstance(paired_modes, Mapping)
        or set(paired_modes) != set(ids)
    ):
        raise ValueError("Require one signed pair for each declared source")
    if formal is None and calibrated is None:
        raise ValueError("Explicit source covariance assumption required")
    residual, responses = _filtered_difference(
        left,
        right,
        filters=filters,
        right_filters=right_filters,
        mode=mode,
        paired_modes={i: paired_modes[i] for i in ids},
        complete=complete,
    )
    # A residual already contains the difference and every signed response.
    # The existing spectral operation now compares it to an exact zero on
    # identical support. This avoids subtracting either operand twice or
    # mistaking marginal model errors for independent source covariance.
    zero = Harmonics(
        np.zeros_like(residual.coefficients.cosine),
        np.zeros_like(residual.coefficients.sine),
    )
    reference = replace(residual, name="Zero residual reference", coefficients=zero)
    spectral = SpectralUncertainty(
        residual,
        reference,
        tuple(responses[i] for i in ids),
        (zero,) * len(ids),
        mode_ids=ids,
        complete=True,
        formal=formal,
        calibrated=calibrated,
    )
    return _PairedFilterModes(
        mode,
        residual,
        MappingProxyType(responses),
        spectral.mode_ids,
        spectral.formal,
        spectral.calibrated,
    )
