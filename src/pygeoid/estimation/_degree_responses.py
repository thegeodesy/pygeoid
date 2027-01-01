"""Label shared source modes and preserve cross-degree covariance."""

from collections.abc import Mapping, Set
from math import fsum

import numpy as np

from ._spectrum_responses import _source_factor


def _degree_responses(
    left, right, left_modes, right_modes, covariance, *, mode_ids, complete
):
    """Mode amplitudes are dimensionless canonical coefficient changes."""
    spectrum = SpectralUncertainty(
        left,
        right,
        left_modes,
        right_modes,
        complete=complete,
        mode_ids=mode_ids,
        formal=covariance,
    )
    if spectrum.formal["amplitude_undefined"].any():
        raise ValueError("Singular degree norm derivative")
    return spectrum.mode_ids, spectrum.formal


class SpectralUncertainty:
    r"""First-order uncertainty of paired degree and cumulative spectra.

    Parameters
    ----------
    left, right : GravityModel
        Aligned canonical fields on explicitly complete support.
    left_modes, right_modes : iterable of Harmonics
        One signed coefficient response per common source, on each field.
        Supply explicit zero harmonics for absent effects.
    mode_ids : iterable of str
        Unique source identities in covariance column order.
    complete : bool
        Must explicitly be true; missing support is not a zero coefficient.
    formal, calibrated : array_like, optional
        Separate source covariance assumptions in squared dimensionless
        source amplitudes. At least one is required. Supply a diagonal
        matrix only when explicitly assuming uncorrelated sources. Neither
        assumption is inferred from the other.

    Attributes
    ----------
    mode_ids : tuple of str
        Source column identities.
    formal, calibrated : dict or None
        Degree labels, powers, amplitudes, signed responses, variances and
        cross-degree covariances for both degree and cumulative transforms.
        Norm derivatives and their covariances are NaN at zero nominal
        norms (identified by the boolean ``amplitude_undefined`` and
        ``cumulative_amplitude_undefined`` arrays). Power derivatives at
        zero are defined and are zero. All magnitudes are dimensionless.

    Raises
    ------
    ValueError
        If the model references, support, ordered source identities or
        covariance assumptions are inconsistent, or a response or its
        variance cannot be represented.

    Notes
    -----
    For the coefficient difference :math:`d` within one degree and
    signed source responses :math:`A` (left minus right), the power
    :math:`d^T d` has Jacobian :math:`J=2d^T A`. Sum powers and rows
    of :math:`J` over the prefix of degrees for cumulative power.
    Divide a power Jacobian by twice its nonzero amplitude for the
    corresponding norm. The output covariance for each transform is
    :math:`J C J^T` with the corresponding Jacobian and source covariance
    :math:`C`. These linearised results exclude second-order uncertainty
    at a zero nominal norm.

    Examples
    --------
    >>> from pygeoid.estimation import SpectralUncertainty
    >>> from pygeoid.models import GlobalGravityModel
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> from dataclasses import replace
    >>> mode = Harmonics([1], [0])
    >>> left = GlobalGravityModel(
    ...     name="A", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m, coefficients=mode)
    >>> right = replace(left, name="B", coefficients=Harmonics([2], [0]))
    >>> result = SpectralUncertainty(
    ...     left, right, [mode], [mode], mode_ids=["common"],
    ...     complete=True, formal=[[0.25]])
    >>> result.formal["power_variance"].tolist()
    [0.0]
    """

    def __init__(
        self,
        left,
        right,
        left_modes,
        right_modes,
        *,
        mode_ids,
        complete,
        formal=None,
        calibrated=None,
    ):
        from pygeoid.models._paired_power import _paired_power

        if any(
            isinstance(x, (str, bytes, Mapping, Set))
            for x in (mode_ids, left_modes, right_modes)
        ):
            raise ValueError("Expected ordered source identities and mode pairs")
        ids = tuple(mode_ids)
        a, b = tuple(left_modes), tuple(right_modes)
        if (
            not ids
            or len(ids) != len(a)
            or len(ids) != len(b)
            or any(not isinstance(x, str) or not x.strip() for x in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Invalid source mode identities")
        if formal is None and calibrated is None:
            raise ValueError("Explicit source covariance assumption required")
        _, _, _, power, _ = _paired_power(left, right, complete=complete)
        transforms = _signed_transforms(left, right, a, b, power)
        self.mode_ids = ids
        for label, cov in (("formal", formal), ("calibrated", calibrated)):
            result = None
            if cov is not None:
                result = {key: value.copy() for key, value in transforms.items()}
                _finish_covariances(result, cov)
            setattr(self, label, result)


def _prefix_sum(rows):
    """Compensate signed responses that cancel across different degrees."""
    total = np.zeros(rows.shape[1])
    correction = np.zeros_like(total)
    result = np.empty_like(rows)
    for i, row in enumerate(rows):
        updated = total + row
        correction += np.where(
            abs(total) >= abs(row), (total - updated) + row, (row - updated) + total
        )
        result[i] = updated + correction
        total = updated
    return result


def _signed_transforms(left, right, a, b, power):
    """Retain valid power responses when a norm derivative is undefined."""
    from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

    if any(not isinstance(v, Harmonics) or v.degree != left.degree for v in (*a, *b)):
        raise ValueError("Explicit aligned mode pairs required")
    first = int(left.first_degree)
    start = harmonic_index(first, 0)
    if any(v.cosine[:start].any() or v.sine[:start].any() for v in (*a, *b)):
        raise ValueError("Response outside the retained degree support")
    labels = np.arange(first, left.degree + 1)
    dp = np.zeros((labels.size, len(a)))
    with np.errstate(over="raise", invalid="raise", under="raise"):
        try:
            for i, n in enumerate(labels):
                lo, hi = harmonic_index(int(n), 0), harmonic_size(int(n))

                def pack(h):
                    return np.r_[h.cosine[lo:hi], h.sine[lo + 1 : hi]]

                delta = pack(left.coefficients) - pack(right.coefficients)
                for j, (x, y) in enumerate(zip(a, b, strict=True)):
                    dp[i, j] = fsum(2 * delta * (pack(x) - pack(y)))
            cp = np.cumsum(power)
            cumulative = _prefix_sum(dp)
            norm, cn = np.sqrt(power), np.sqrt(cp)
            dn, dc = np.full_like(dp, np.nan), np.full_like(dp, np.nan)
            np.divide(dp, 2 * norm[:, None], out=dn, where=norm[:, None] != 0)
            np.divide(cumulative, 2 * cn[:, None], out=dc, where=cn[:, None] != 0)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Unrepresentable spectral response") from exc
    return dict(
        degree=labels,
        power=power,
        amplitude=norm,
        power_response=dp,
        amplitude_response=dn,
        cumulative_power=cp,
        cumulative_amplitude=cn,
        cumulative_power_response=cumulative,
        cumulative_amplitude_response=dc,
    )


def _finish_covariances(result, covariance):
    if (
        hasattr(covariance, "units")
        or np.ma.is_masked(covariance)
        or np.asarray(covariance).dtype.kind not in "fiu"
    ):
        raise ValueError("Expected unmasked real source covariance")
    cov = np.asarray(covariance, dtype=float)
    if (
        cov.shape != (result["power_response"].shape[1],) * 2
        or not np.isfinite(cov).all()
    ):
        raise ValueError("Explicit finite source covariance required")
    std, factor = _source_factor(cov)
    for prefix in ("", "cumulative_"):
        undefined = result[prefix + "amplitude"] == 0
        result[prefix + "amplitude_undefined"] = undefined
        for key in (prefix + "power", prefix + "amplitude"):
            r = result[key + "_response"]
            valid = ~undefined if key.endswith("amplitude") else np.ones_like(undefined)
            with np.errstate(over="ignore", invalid="ignore"):
                projected = (r[valid] * std) @ factor
                block = projected @ projected.T
            if not np.isfinite(block).all() or np.any(
                (np.diag(block) == 0) & np.any(projected != 0, axis=1)
            ):
                raise ValueError("Unrepresentable spectral covariance")
            matrix = np.full((len(r), len(r)), np.nan)
            matrix[np.ix_(valid, valid)] = block
            result[key + "_covariance"] = matrix
            result[key + "_variance"] = np.diag(matrix).copy()
