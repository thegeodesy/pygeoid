"""Two distinct scalar contrasts of labelled acceleration vectors."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from ._reference_vectors import _norm, _reference_vectors, _ReferenceVectorComparison

_ACC = u.m / u.s**2


@dataclass(frozen=True, slots=True, eq=False)
class _VectorNormContrast:
    r"""Scalar contrasts of two vectors on a common labelled support.

    Attributes
    ----------
    comparison : _ReferenceVectorComparison
        The existing matched Cartesian operands and vector residual;
        use the scalar status fields below for these contrast diagnostics.
    norm_of_difference : ObservationVector
        Nonnegative :math:`\|\boldsymbol{a}-\boldsymbol{b}\|`.
    difference_of_norms : ObservationVector
        Signed :math:`\|\boldsymbol{a}\|-\|\boldsymbol{b}\|`.
    residual_status, magnitude_status : tuple of str
        Per-row status for the respective scalar: 'available', 'missing'
        or 'singular norm'. The latter cannot carry a regular first-order
        response. Scalar masks include both missing and singular rows.
    """

    comparison: _ReferenceVectorComparison
    norm_of_difference: ObservationVector
    difference_of_norms: ObservationVector
    residual_status: tuple[str, ...]
    magnitude_status: tuple[str, ...]

    @property
    def ids(self):
        """Return matched evaluation IDs in the original left input order."""
        return self.norm_of_difference.ids


def _vector_norm_contrast(
    left, right, *, unit, left_pole_longitudes=None, right_pole_longitudes=None
):
    r"""Compare magnitudes before and after vector subtraction.

    Parameters
    ----------
    left, right : thegeodesy.fields.VectorSamples
        Existing labelled acceleration vectors on the same dated physical
        supports, body, coordinate frame and reference ellipsoid. Each
        uses the declared Cartesian frame or a local NED/ENU basis.
        Right-hand IDs may arrive in another order.
    unit : pint.Unit
        Explicit output acceleration unit, m/s² or mGal.
    left_pole_longitudes, right_pole_longitudes : mapping, optional
        Specific meridians at polar evaluations for each local basis, as for
        the existing common-frame vector comparison.

    Returns
    -------
    _VectorNormContrast
        Both magnitudes, separate availability status and the original
        common-frame comparison. The mask in each scalar channel includes
        all input exclusions and its own undefined first-order norms.

    Notes
    -----
    The residual is formed in common body-fixed Cartesian axes before
    taking its norm. The signed difference of the two norms is calculated
    independently using the existing common-frame vectors and norm
    differential. These are different physical quantities, even for
    exactly opposing vectors. Signed shared
    source responses are retained through rotation, subtraction and regular
    norm derivatives. An exact zero residual has zero norm; an uncertain
    zero has an undefined norm differential and is masked, regardless of
    whether the individual norms are regular. Missing and singular scalar
    rows retain zero placeholders, never interpreted as physical results.
    No continuation, tide, datum or epoch conversion is performed.

    Examples
    --------
    >>> from thegeodesy.fields import FieldSites, VectorSamples
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> e = Ellipsoid("S", "Earth", 2*u.m, 0)
    >>> p = Position([2,0,0]*u.m, e, "F", Epoch(2451545, scale="tt"))
    >>> sites = FieldSites({"P": Site("P", p)})
    >>> def vector(x):
    ...     return VectorSamples(sites, tuple(
    ...         ObservationVector(sites.ids, Quantity.exact([v]*_ACC))
    ...         for v in (x, 0, 0)), "F")
    >>> result = _vector_norm_contrast(vector(3), vector(-3), unit=_ACC)
    >>> result.norm_of_difference.values.nominal.magnitude.tolist()
    [6.0]
    >>> result.difference_of_norms.values.nominal.magnitude.tolist()
    [0.0]
    """
    if unit not in (_ACC, u.mGal):
        raise ValueError("Expected an explicit m/s² or mGal unit")
    comparison = _reference_vectors(
        left,
        right,
        physical_pole_longitudes=left_pole_longitudes,
        normal_pole_longitudes=right_pole_longitudes,
    )
    residual = comparison.vector_residual
    values, differences, statuses, difference_statuses = [], [], [], []
    placeholder = Quantity.exact(0 * unit)

    def measured_norm(samples, index):
        vector = Quantity.stack(c.values[index] for c in samples.components)
        # Taking a row from a measured vector can retain zero response
        # matrices for sources active at other rows. An all-zero response
        # is not uncertainty at this zero vector (including cancellation).
        if not np.any(vector.nominal.magnitude) and not any(
            matrix.count_nonzero() for matrix in vector.responses.values()
        ):
            return Quantity.exact(0 * _ACC)
        return _norm(vector)

    for i, row in enumerate(comparison.rows):
        if row.missing:
            norm, status = None, "missing"
            difference, difference_status = None, "missing"
        else:
            norm = measured_norm(residual, i)
            status = "singular norm" if norm is None else "available"
            difference = row.norm_difference
            if difference is None:
                # Revisit only an apparent singularity: a source basis
                # retained with zero entries is an exact zero, not an
                # undefined norm differential.
                a = measured_norm(comparison.physical_cartesian, i)
                b = measured_norm(comparison.normal_cartesian, i)
                difference = None if a is None or b is None else a - b
            difference_status = "singular norm" if difference is None else "available"
        values.append(placeholder if norm is None else norm.to(unit))
        statuses.append(status)
        differences.append(placeholder if difference is None else difference.to(unit))
        difference_statuses.append(difference_status)

    def rows(data, status):
        return ObservationVector(
            residual.sites.ids,
            Quantity.stack(data),
            [s != "available" for s in status],
        )

    return _VectorNormContrast(
        comparison,
        rows(values, statuses),
        rows(differences, difference_statuses),
        tuple(statuses),
        tuple(difference_statuses),
    )
