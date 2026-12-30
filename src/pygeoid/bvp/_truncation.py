"""Truncation coefficients for Stokes's integral."""

from numbers import Integral

import numpy as np
from thegeodesy.numerics import legendre as _legendre
from thegeodesy.numerics import legendre_moments, legendre_product_integrals

from ._kernels import _angle, _stokes, _vening

__all__ = ["molodensky_truncation_coefficients", "paul_coefficients"]


def _validate_quadrature(options):
    if options.keys() - {"epsabs", "epsrel", "limit", "points"}:
        raise ValueError("Supply only epsabs, epsrel, limit or points for quadrature")


def _degree(n):
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
        raise ValueError("Expected a non-negative integer degree")
    return int(n)


def _qn_hagiwara(psi, n_max):
    """Molodensky's truncation coefficients by Hagiwara (1976)."""
    t = np.cos(psi)
    p = _legendre(n_max + 2, t)

    n = np.arange(n_max + 2)
    In = (p[n + 1] - p[n - 1]) / (2 * n + 1)

    n = np.arange(n_max + 1)
    J = ((n + 1) * In[n + 1] + n * In[n - 1]) / (2 * n + 1)

    K = np.empty(n_max + 1)
    s = np.sin(psi / 2)
    K[0] = 0.5 * (1 / s - 1)
    K[1] = K[0] - (1 - s)

    n = np.arange(2, n_max + 1)
    for i in n:
        K[i] = -In[i - 1] / (2 * s) + 2 * K[i - 1] - K[i - 2]

    q = n * _stokes(psi) * (p[n - 1] - t * p[n])
    q += np.sin(psi) * p[n] * _vening(psi)
    q += 2 * K[n] + 2 * In[n] + 9 * J[n]
    q *= -1 / ((n - 1) * (n + 2))

    return q


def _qn_numerical(psi, degree, *, complement=False, **options):
    """Integrate in angle so the area factor cancels the singularity."""

    # A very short interval near pi can have only a few representable
    # angles. Measure from the antipode to preserve the small area factor.
    reverse = psi > np.pi / 2

    def integrand(x):
        angle = np.pi - x if reverse else x
        return _stokes(angle) * np.sin(x)

    def coordinate(x):
        return -np.cos(x) if reverse else np.cos(x)

    start, stop = (0, psi) if complement else (psi, np.pi)
    if reverse:
        start, stop = 0, np.pi - psi
        if options.get("points") is not None:
            options["points"] = np.pi - np.asarray(options["points"])
    return legendre_moments(
        degree, integrand, interval=(start, stop), coordinate=coordinate, **options
    )


def molodensky_truncation_coefficients(
    spherical_distance, degree_n: int, method: str = "hagiwara", **kwargs
) -> np.ndarray:
    r"""Evaluate Molodensky's truncation coefficients Qn.

    Compute sequence of Molodensky's truncation coefficients for all degrees
    from 0 to degree_n (inclusive).

    Parameters
    ----------
    spherical_distance : pint.Quantity
        Scalar angular radius in [0, 180] degrees.
    degree_n : int
        Maximum degree of the coefficients.
    method : {'hagiwara', 'numerical'}, optional
        Controls how coefficients are calculated.

        * 'hagiwara' calculates coefficients by Hagiwara (1976) recurrence relations.

        * 'numerical' calculates coefficients by numerical integration.

        Default is 'hagiwara'.

    **kwargs
        For numerical integration, pass epsabs, epsrel, limit or points
        to `scipy.integrate.quad_vec`. Breakpoints are in radians.
        The absolute and relative tolerances default to 1e-11.

    Returns
    -------
    numpy.ndarray
        Dimensionless coefficients for degrees 0 through degree_n.

    Raises
    ------
    TypeError, ValueError
        For invalid angles, degrees, methods or options.
    ArithmeticError
        If adaptive quadrature fails to converge.

    Notes
    -----
    The Molodensky's truncation coefficients :math:`Q_n` of degree :math:`n`
    are defined as:

        .. math::
            Q_n \left(\psi_0\right) = \int\limits_{\psi_0}^{\pi}
            S\left(\psi\right) P_n \left(\cos{\psi} \right) \sin{\psi} d\psi,

    where :math:`S\left(\psi\right)` -- Stokes function,
    :math:`P_n` -- Legendre polynomial, :math:`\psi` -- spherical distance.

    Hagiwara's recurrence uses closed forms for degrees zero and one.
    Within 0.01 radians of either endpoint use adaptive angular integration
    to avoid cancellation in the recurrence. The numerical method integrates
    every degree directly. The adaptive error estimate uses the maximum
    norm across degrees.

    Examples
    --------
    >>> from pygeoid.bvp import molodensky_truncation_coefficients
    >>> from thegeodesy import u
    >>> molodensky_truncation_coefficients(60 * u.deg, 1).round(4).tolist()
    [-0.7611, -0.8543]

    References
    ----------
    - Molodensky MS, Yeremeyev VF, Yurkina MI (1962) Methods for study
      of the external gravitational field and figure of the Earth.
      Translated from Russian, Israeli Programme for Scientific Translations,
      Jerusalem.
    - Hagiwara Y (1976) A new formula for evaluating the truncation
      error coefficient. Bulletin Geodesique 50:131-135.

    """
    if method not in ("hagiwara", "numerical"):
        raise ValueError("Expected hagiwara or numerical method")
    _validate_quadrature(kwargs)
    psi = _angle(spherical_distance, cap=True)
    degree_n = _degree(degree_n)
    if method != "numerical" and kwargs:
        raise ValueError("Quadrature options require the numerical method")

    if psi == 0 or (method == "hagiwara" and psi < 0.01):
        full = np.array([2 / (i - 1) if i > 1 else 0.0 for i in range(degree_n + 1)])
        if psi == 0:
            return full
        return full - _qn_numerical(psi, degree_n, complement=True)
    if psi == np.pi:
        return np.zeros(degree_n + 1)
    if method == "numerical" or np.pi - psi < 0.01:
        return _qn_numerical(psi, degree_n, **kwargs)

    q = np.empty(degree_n + 1)
    t = np.sin(psi / 2)
    q[0] = (
        -4 * t
        + 5 * t**2
        + 6 * t**3
        - 7 * t**4
        + (6 * t**2 - 6 * t**4) * np.log(t * (1 + t))
    )
    if degree_n > 0:
        log1 = np.log(t * (1 + t))
        log2 = 2 * np.log(1 + t)
        q[1] = (
            -2 * t
            + 4 * t**2
            + 28 / 3 * t**3
            - 14 * t**4
            - 8 * t**5
            + 32 / 3 * t**6
            + (6 * t**2 - 12 * t**4 + 8 * t**6) * log1
            - log2
        )

    if degree_n > 1:
        q[2:] = _qn_hagiwara(psi, degree_n)
    return q


def paul_coefficients(
    spherical_distance, n: int, k: int | None = None, method: str = "paul", **kwargs
) -> np.ndarray:
    r"""Return Paul's coefficients.

    In the original article (1973) the Paul's coefficients are denoted as Rnk,
    but in many later articles they are denoted as enk.

    Parameters
    ----------
    spherical_distance : pint.Quantity
        Scalar angular radius in [0, 180] degrees.
    n,k : int
        Degrees of the coefficients. `k` by default is None,
        i.e. it is equal to `n`.
    method : {'paul', 'numerical'}, optional
        Controls how coefficients are calculated.

        * 'paul' uses Paul (1973) recurrence relations. Within 0.01 radians
          of an endpoint, integrate the smaller cap by Gauss–Legendre
          quadrature, using orthogonality for a complement.

        * 'numerical' calculates coefficients by numerical integration.

        Default is 'paul'.

    **kwargs
        Without options, 'numerical' uses Gauss–Legendre quadrature.
        Supplying epsabs, epsrel, limit or points selects adaptive integration.
        Breakpoints are cosines of spherical distances. Both tolerances
        default to 1.49e-8 and the subdivision limit to 1000. The adaptive
        error estimate now uses the maximum norm of the whole matrix
        instead of separate tests for each entry. Small entries may need
        tighter tolerances.

    Returns
    -------
    numpy.ndarray
        Dimensionless integrals for degrees 0 through n along rows
        and 0 through k along columns, shape (n + 1, k + 1).

    Raises
    ------
    TypeError, ValueError
        For invalid angles, degrees, methods or options.
    ArithmeticError
        If adaptive quadrature fails to converge.

    Notes
    -----
    Paul's coefficients :math:`e_{nk}` of degrees :math:`n` and :math:`k`
    are defined as:

        .. math::
            e_{nk} \left(\psi_0\right) =
            \int\limits_{\psi_0}^{\pi}
            P_n \left(\cos{\psi}\right) P_k \left(\cos{\psi}\right)
            \sin{\psi} d\psi,


    where :math:`P_n` and :math:`P_k` are Legendre polynomial of degrees
    :math:`n` and :math:`k` respectively, :math:`\psi` is the spherical
    distance.

    Note that in the original article the Paul's coefficients are denoted as
    :math:`R_{n,k}`.

    References
    ----------
    - Paul MK (1973) A method of evaluating the truncation error
      coefficients for geoidal height. Bull Geodesique 110:413-425.

    Examples
    --------
    >>> from pygeoid.bvp import paul_coefficients
    >>> from thegeodesy import u
    >>> paul_coefficients(60 * u.deg, 0, 1).round(3).tolist()
    [[1.5, -0.375]]

    """

    if method not in ("paul", "numerical"):
        raise ValueError("Expected paul or numerical method")
    _validate_quadrature(kwargs)
    psi = _angle(spherical_distance, cap=True)
    n = _degree(n)
    k = n if k is None else _degree(k)
    if method != "numerical" and kwargs:
        raise ValueError("Quadrature options require the numerical method")

    if psi == np.pi:
        return np.zeros((n + 1, k + 1))

    # At either pole cos(psi) can round to the endpoint. Form the
    # width directly in 1-x for the omitted cap or 1+x for the retained cap.
    if psi == 0 or (method == "paul" and psi < 0.01):
        full = np.zeros((n + 1, k + 1))
        np.fill_diagonal(full, 2 / (2 * np.arange(min(n, k) + 1) + 1))
        if psi == 0:
            return full
        width = 2 * np.sin(psi / 2) ** 2
        return full - legendre_product_integrals(
            n, k, interval=(0, width), coordinate="1-x", method="gauss"
        )

    if method == "paul" and np.pi - psi >= 0.01:
        return legendre_product_integrals(n, k, interval=(-1, np.cos(psi)))

    width = 2 * np.sin((np.pi - psi) / 2) ** 2
    if kwargs:
        if kwargs.get("points") is not None:
            kwargs["points"] = 1 + np.asarray(kwargs["points"])
        kwargs.setdefault("epsabs", 1.49e-8)
        kwargs.setdefault("epsrel", 1.49e-8)
        kwargs.setdefault("limit", 1000)
    return legendre_product_integrals(
        n,
        k,
        interval=(0, width),
        coordinate="1+x",
        method="adaptive" if kwargs else "gauss",
        **kwargs,
    )
