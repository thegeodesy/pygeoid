"""Join independently smoothed fields' signed Gaussian width responses."""

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from pygeoid.models._degree_filter import _degree_filter, _filtered_difference
from pygeoid.models._gaussian_smoothing import GaussianFilter

from ._interval_covariance import _ordered
from ._transfer_modes import _gaussian_transfer_response


class _PairedWidthResponse(NamedTuple):
    left: object
    right: object
    residual: object
    mode_ids: tuple[str, ...]
    responses: Mapping
    left_weight_responses: Mapping
    right_weight_responses: Mapping


def _paired_width_response(
    left,
    right,
    *,
    left_filter,
    right_filter,
    left_modes,
    right_modes,
    mode_ids,
    complete,
    previous,
):
    """Join two independently specified Gaussian width responses.

    Parameters
    ----------
    left, right : GravityModel
        Unfiltered, already aligned fields on complete common degree support.
    left_filter, right_filter : GaussianFilter
        Independently declared nominal smoothing parameters. Their
        filter-history identities do not imply shared uncertainty.
    left_modes, right_modes : mapping of str to pint.Quantity
        Signed scalar width directions per dimensionless source amplitude,
        in the corresponding filter's angular or metric units. Identical
        source labels identify the same uncertainty direction; an absent
        label explicitly declares no width effect on that side. Metric
        conversion radii are held fixed.
    mode_ids : iterable of str
        Explicit common source column order, exactly the union of labels.
    complete : tuple of bool
        Both True, independently declaring complete retained support.
    previous : tuple of tuple
        Both empty, independently declaring no prior filter.

    Returns
    -------
    _PairedWidthResponse
        Original separate filter application records, left-minus-right
        nominal residual and combined signed response fields. Transfer
        response vectors on each side are retained in source order,
        including explicit zeros for absent effects.

    Notes
    -----
    Apply the existing Gaussian transfer and its directional derivative:
    T(n) = exp(-n² sigma²/2), d(TC) = dT C for fixed coefficients.
    Combine signed source responses before any uncertainty propagation.
    Equal widths, definitions or filter names do not establish shared
    uncertainty. No covariance, coefficient uncertainty, conversion-radius
    uncertainty, physical reference conversion or filter history is inferred.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> from pygeoid.models import GravityModel
    >>> model = GravityModel(name="M", body="Earth", frame="F",
    ...     tide_system="zero-tide", gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([1, 2, 0], [0, 0, 0]))
    >>> f = GaussianFilter(length=6*u.rad, definition="6sigma", identity="F")
    >>> result = _paired_width_response(
    ...     model, model, left_filter=f, right_filter=f,
    ...     left_modes={"shared": 1*u.rad}, right_modes={"shared": 1*u.rad},
    ...     mode_ids=["shared"], complete=(True, True), previous=((), ()))
    >>> result.responses["shared"].cosine.tolist()
    [0.0, 0.0, 0.0]
    """
    if not isinstance(left_filter, GaussianFilter) or not isinstance(
        right_filter, GaussianFilter
    ):
        raise TypeError("Expected independent Gaussian filter declarations")
    if complete != (True, True) or any(flag is not True for flag in complete):
        raise ValueError("Require explicit complete paired support")
    if previous != ((), ()):
        raise ValueError("Require explicitly empty prior filter histories")
    ids = _ordered(mode_ids)
    if (
        not ids
        or any(not isinstance(k, str) or not k or k.strip() != k for k in ids)
        or len(set(ids)) != len(ids)
        or not isinstance(left_modes, Mapping)
        or not isinstance(right_modes, Mapping)
        or set(left_modes) | set(right_modes) != set(ids)
    ):
        raise ValueError("Expected exact common width source identities")

    def run(model, gaussian, modes):
        application = gaussian.apply(model, complete=True, modes={}, previous=())
        variations, responses = {}, {}
        original = replace(application.original, errors={})
        radius = None if gaussian.radius is None else 0 * gaussian.radius.units
        for key in ids:
            dt = (
                _gaussian_transfer_response(
                    gaussian, application.degrees, modes[key], radius
                )
                if key in modes
                else np.zeros_like(application.weights)
            )
            dt.setflags(write=False)
            variations[key] = dt
            responses[key] = _degree_filter(
                original, application.degrees, dt, complete=True
            ).coefficients
        return application, variations, responses

    a, da, ar = run(left, left_filter, left_modes)
    b, db, br = run(right, right_filter, right_modes)
    residual, responses = _filtered_difference(
        a.filtered,
        b.filtered,
        filters=(),
        mode="residual",
        paired_modes={key: (ar[key], br[key]) for key in ids},
        complete=complete,
    )
    return _PairedWidthResponse(
        a,
        b,
        residual,
        ids,
        MappingProxyType(responses),
        MappingProxyType(da),
        MappingProxyType(db),
    )
