"""Signed first-order degree powers and norm responses."""

import numpy as np
from thegeodesy.analysis import covariance_factor


def _spectrum_responses(difference, degree, response, source_covariance):
    """Return degree labels, powers, their responses and cumulative responses.

    response has one row per coefficient and one column per explicitly
    supplied source, including shared-reference effects with their signs.
    Source covariance is required; missing responses do not mean zero.
    """
    for raw in (difference, degree, response, source_covariance):
        if (
            hasattr(raw, "units")
            or np.ma.is_masked(raw)
            or np.asarray(raw).dtype.kind not in "fiu"
        ):
            raise ValueError("Expected unmasked real numerical magnitudes")
    d = np.asarray(difference, dtype=float)
    n = np.asarray(degree)
    a = np.asarray(response, dtype=float)
    cov = np.asarray(source_covariance, dtype=float)
    if (
        d.ndim != 1
        or not d.size
        or n.shape != d.shape
        or n.dtype.kind not in "iu"
        or np.any(n < 0)
    ):
        raise ValueError("Invalid degree support")
    if (
        a.ndim != 2
        or not a.shape[1]
        or a.shape[0] != d.size
        or cov.shape != (a.shape[1],) * 2
        or not all(np.isfinite(x).all() for x in (d, a, cov))
    ):
        raise ValueError("Explicit finite responses and source covariance required")
    # Normalise before testing definiteness so a large source variance
    # cannot hide an impossible covariance between smaller sources.
    diagonal = np.diag(cov)
    if (
        not np.array_equal(cov, cov.T)
        or np.any(diagonal < 0)
        or np.any(cov[diagonal == 0] != 0)
    ):
        raise ValueError("Invalid source covariance")
    std = np.sqrt(diagonal)
    scale = np.where(std == 0, 1, std)
    with np.errstate(over="ignore"):
        factor = covariance_factor(cov / scale[:, None] / scale)
    labels, inv = np.unique(n, return_inverse=True)
    with np.errstate(over="raise", invalid="raise", under="raise"):
        try:
            power = np.bincount(inv, weights=d * d)
            if not np.isfinite(power).all():
                raise ValueError("Unrepresentable spectral power")
            dp = np.zeros((labels.size, a.shape[1]))
            np.add.at(dp, inv, 2 * d[:, None] * a)
            if np.any(power == 0):
                raise ValueError("Singular degree norm derivative")
            norm = np.sqrt(power)
            dn = dp / (2 * norm[:, None])
            cumulative = np.cumsum(dp, axis=0)
            cumulative_power = np.cumsum(power)
            cumulative_amplitude = np.sqrt(cumulative_power)
            cumulative_norm = cumulative / (2 * cumulative_amplitude[:, None])
        except FloatingPointError as exc:
            raise ValueError("Unrepresentable spectral response") from exc

    def variance(r):
        with np.errstate(over="ignore", invalid="ignore"):
            projected = (r * std) @ factor
            result = np.sum(projected**2, axis=1)
        if not np.isfinite(result).all() or np.any(
            (result == 0) & np.any(projected != 0, axis=1)
        ):
            raise ValueError("Unrepresentable spectral variance")
        return result

    return dict(
        degree=labels,
        power=power,
        amplitude=norm,
        power_response=dp,
        amplitude_response=dn,
        power_variance=variance(dp),
        amplitude_variance=variance(dn),
        cumulative_power=cumulative_power,
        cumulative_amplitude=cumulative_amplitude,
        cumulative_power_response=cumulative,
        cumulative_amplitude_response=cumulative_norm,
        cumulative_power_variance=variance(cumulative),
        cumulative_amplitude_variance=variance(cumulative_norm),
    )
