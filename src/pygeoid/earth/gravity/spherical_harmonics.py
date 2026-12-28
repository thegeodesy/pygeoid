"""
Auxiliarry functions for the pointwise gravity spherical harmonics expansion.
"""

import warnings

import numpy as np
from joblib import Parallel, delayed

from pygeoid.conventions import units as u
from pygeoid.numerics.legendre import lplm, lplm_d1

np.seterr(over="raise")


def _longitude_terms(longitudes, degrees):
    angles = longitudes[:, None] * degrees
    return np.array([np.cos(angles), np.sin(angles)])


def expand_parallel(x, q, lon, degrees, in_coeff_func, sum_func, *args):
    """Evaluate rows, sharing longitude terms only for a common meridian grid."""
    shared = None
    if np.all(lon == lon[:1]):
        shared = _longitude_terms(lon[0], degrees)

    def row(i):
        terms = shared if shared is not None else _longitude_terms(lon[i], degrees)
        return expand_circle(
            x[i],
            q[i],
            in_coeff_func,
            sum_func,
            len(degrees) - 1,
            degrees,
            *args[:-1],
            terms,
            args[-1],
        )

    if len(lon) == 1:
        return np.array([row(0)])
    return np.array(Parallel(n_jobs=-1)(delayed(row)(i) for i in range(len(lon))))


def expand_circle(x, q, in_coeff_func, sum_func, *args):
    if q.size == 1:
        in_coeff = in_coeff_func(x, q, *args[:-2])

    values = []
    for j in range(args[-2][0].shape[0]):
        if q.size > 1:
            in_coeff = in_coeff_func(x[j], q[j], *args[:-2])

        out = sum_func(in_coeff, args[-2][:, j], args[-1])
        values.append(out)

    return values


def common_precompute(lat, lon, r, r0, lmax):
    """Keep the broadcast shape while arranging the last axis into rows."""
    lat, lon, r = np.broadcast_arrays(lat, lon, r, subok=True)
    if not lat.size:
        raise ValueError("At least one evaluation site is required.")
    width = lat.shape[-1] if lat.ndim else 1
    lat_rows, lon_rows, radii = (a.reshape(-1, width) for a in (lat, lon, r))

    # A circle admits one Legendre expansion only at fixed latitude and radius.
    if np.all(lat_rows == lat_rows[:, :1]) and np.all(radii == radii[:, :1]):
        lat_rows = lat_rows[:, 0]
        radii = radii[:, 0]

    x = lat_rows.to_value(u.rad)
    q = u.Quantity(r0 / radii).to_value(u.one)

    if np.any(q > 1.01):
        warnings.filterwarnings("once")
        warnings.warn("Possible singularity in downward continuation, r << r0")

    return lat, lon_rows, np.arange(lmax + 1), x, q


def _polar_terms(lmax, sine, cosine):
    """Evaluate P, dP/dphi and m*P/cos(phi) even on the rotation axis.

    In the fully normalised degree recurrence (NIST DLMF 14.10.3,
    without the Condon-Shortley phase), carry the first factor of
    cos(phi) separately for every positive order. Differentiate the
    recurrence in latitude so no division by that factor is needed.
    """
    p = np.zeros((lmax + 1, lmax + 1))
    dp = np.zeros_like(p)
    scaled = np.zeros_like(p)
    p[0, 0] = 1
    orders = np.arange(lmax + 1)
    for n in range(1, lmax + 1):
        diagonal = np.sqrt(3 if n == 1 else (2 * n + 1) / (2 * n))
        scaled[n, n] = diagonal * p[n - 1, n - 1]
        p[n, n] = cosine * scaled[n, n]
        dp[n, n] = -n * sine * scaled[n, n]

        if n == 1:
            p[1, 0] = np.sqrt(3) * sine
            dp[1, 0] = np.sqrt(3) * cosine
            continue
        m = orders[:n]
        a = np.sqrt((4 * n * n - 1) / (n * n - m * m))
        b = np.sqrt(
            ((n - 1) ** 2 - m * m) * (2 * n + 1) / ((n * n - m * m) * (2 * n - 3))
        )
        p[n, :n] = a * sine * p[n - 1, :n] - b * p[n - 2, :n]
        scaled[n, :n] = a * sine * scaled[n - 1, :n] - b * scaled[n - 2, :n]
        dp[n, :n] = (
            a * (cosine * p[n - 1, :n] + sine * dp[n - 1, :n]) - b * dp[n - 2, :n]
        )
    return p, dp, scaled * orders


def _terms(phi, lmax, *, gradient=False):
    x, c = np.sin(phi), np.cos(phi)
    # Switch algorithms when recovering cos(phi) from sin(phi) loses
    # precision. Only an actual pole has zero horizontal radius.
    if c < 0.05:
        return _polar_terms(lmax, x, 0.0 if abs(phi) == np.pi / 2 else c)
    if gradient:
        p, derivative = lplm_d1(lmax, x)
        return p, c * derivative, p * np.arange(lmax + 1) / c
    return lplm(lmax, x), None, None


def in_coeff_potential(phi, q, lmax, degrees):
    return np.power(q, degrees)[:, None] * _terms(phi, lmax)[0]


def sum_potential(in_coeff, cosin, cilm):
    return np.sum(in_coeff * (cilm[0] * cosin[0] + cilm[1] * cosin[1]))


def in_coeff_r_derivative(phi, q, lmax, degrees):
    return (degrees + 1)[:, None] * in_coeff_potential(phi, q, lmax, degrees)


def in_coeff_lat_derivative(phi, q, lmax, degrees):
    return np.power(q, degrees)[:, None] * _terms(phi, lmax, gradient=True)[1]


def in_coeff_lon_derivative(phi, q, lmax, degrees):
    return np.power(q, degrees)[:, None] * _terms(phi, lmax, gradient=True)[2]


def sum_lon_derivative(in_coeff, cosin, cilm):
    return np.sum(in_coeff * (cilm[0] * cosin[1] - cilm[1] * cosin[0]))


def in_coeff_gradient(phi, q, lmax, degrees):
    p, north, east = _terms(phi, lmax, gradient=True)
    powers = np.power(q, degrees)[:, None]
    return powers * (degrees + 1)[:, None] * p, powers * north, powers * east


def sum_gradient(in_coeff, cosin, cilm):
    radial, north, east = in_coeff
    return (
        sum_potential(north, cosin, cilm),
        sum_lon_derivative(east, cosin, cilm),
        sum_potential(radial, cosin, cilm),
    )


def in_coeff_gravity_anomaly(phi, q, lmax, degrees):
    p = _terms(phi, lmax)[0]
    q = np.power(q, degrees)

    l_coeff = np.tile(q * (degrees - 1), (lmax + 1, 1)).T
    in_coeff = l_coeff * p

    return in_coeff


def get_lmax(cilm, lmax=None):
    """Return truncated coefficients and maximum degree."""
    lmax_comp = cilm[0].shape[0] - 1
    if (lmax is not None) and (0 < lmax < lmax_comp):
        cilm = cilm[:, : lmax + 1, : lmax + 1]
        lmax_comp = lmax
    return cilm, lmax_comp
