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

    x = np.sin(lat_rows)
    q = u.Quantity(r0 / radii).to_value(u.one)

    if np.any(q > 1.01):
        warnings.filterwarnings("once")
        warnings.warn("Possible singularity in downward continuation, r << r0")

    return lat, lon_rows, np.arange(lmax + 1), x, q


def in_coeff_potential(x, q, lmax, degrees):
    p = lplm(lmax, x)

    q = np.power(q, degrees)

    l_coeff = np.tile(q, (lmax + 1, 1)).T
    in_coeff = l_coeff * p

    return in_coeff


def sum_potential(in_coeff, cosin, cilm):
    cosm_sinm_sum = cilm[0] * cosin[0] + cilm[1] * cosin[1]
    pot = np.sum(in_coeff * (cosm_sinm_sum))
    return pot


def in_coeff_r_derivative(x, q, lmax, degrees):
    p = lplm(lmax, x)
    q = np.power(q, degrees)

    l_coeff = np.tile(q * (degrees + 1), (lmax + 1, 1)).T
    in_coeff = l_coeff * p

    return in_coeff


def in_coeff_lat_derivative(x, q, lmax, degrees):
    pole = np.allclose(x, -1) | np.allclose(x, 1)
    if not pole:
        _, p_d1 = lplm_d1(lmax, x)
        q = np.power(q, degrees)
        l_coeff = np.tile(q, (lmax + 1, 1)).T
        in_coeff = l_coeff * p_d1
    else:
        in_coeff = 0.0

    return in_coeff


def sum_lat_derivative(in_coeff, cosin, cilm):
    if not np.all(in_coeff == 0.0):
        cosm_sinm_sum = cilm[0] * cosin[0] + cilm[1] * cosin[1]
        lat_d = np.sum(in_coeff * (cosm_sinm_sum))
    else:
        lat_d = 0.0

    return lat_d


def in_coeff_lon_derivative(x, q, lmax, degrees, m_coeff):
    pole = np.allclose(x, -1) | np.allclose(x, 1)
    if not pole:
        p = lplm(lmax, x)
        q = np.power(q, degrees)
        l_coeff = np.tile(q, (lmax + 1, 1)).T
        in_coeff = l_coeff * m_coeff * p
    else:
        in_coeff = 0.0

    return in_coeff


def sum_lon_derivative(in_coeff, cosin, cilm):
    if not np.all(in_coeff == 0.0):
        lon_d = np.sum(in_coeff * (-cilm[1] * cosin[0] + cilm[0] * cosin[1]))
    else:
        lon_d = 0.0

    return lon_d


def in_coeff_gradient(x, q, lmax, degrees, m_coeff):

    p, p_d1 = lplm_d1(lmax, x)
    q = np.power(q, degrees)

    l_coeff_1 = np.tile(q, (lmax + 1, 1)).T
    l_coeff_rad_d = np.tile(q * (degrees + 1), (lmax + 1, 1)).T

    in_coeff_rad_d = l_coeff_rad_d * p

    if p_d1 is not None:
        in_coeff_lat_d = l_coeff_1 * p_d1
        in_coeff_lon_d = l_coeff_1 * m_coeff * p
    else:
        in_coeff_lat_d = in_coeff_lon_d = 0.0

    in_coeff = (in_coeff_rad_d, in_coeff_lat_d, in_coeff_lon_d)

    return in_coeff


def sum_gradient(in_coeff, cosin, cilm):
    cosm_sinm_sum = cilm[0] * cosin[0] + cilm[1] * cosin[1]

    rad_d = np.sum(in_coeff[0] * (cosm_sinm_sum))

    if not np.all(in_coeff[1:] == 0.0):
        lat_d = np.sum(in_coeff[1] * (cosm_sinm_sum))
        lon_d = np.sum(in_coeff[2] * (-cilm[1] * cosin[0] + cilm[0] * cosin[1]))
    else:
        lat_d = lon_d = 0.0

    return (lat_d, lon_d, rad_d)


def in_coeff_gravity_anomaly(x, q, lmax, degrees):
    p = lplm(lmax, x)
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
