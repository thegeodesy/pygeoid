"""Legendre polynomials and functions."""

from importlib import import_module

import numpy as np

__all__ = ["legendre", "lplm", "lplm_d1"]


def _backend():
    try:
        return import_module("pyshtools.legendre")
    except ModuleNotFoundError as exc:
        if exc.name not in ("pyshtools", "pyshtools.legendre"):
            raise
        raise ImportError("Install pygeoid[harmonics] for Legendre functions") from exc


def legendre(lmax, x, *args, **kwargs):
    """Legendre polynomials through degree ``lmax``.

    Requires the ``pygeoid[harmonics]`` extra.
    This is a thin wrapper around :func:`pyshtools.legendre.PLegendre`.
    """
    return _backend().PLegendre(lmax, x, *args, **kwargs)


def _lplm_index(lmax):
    """Change index for 1d pyshtools array to 2d array."""
    return np.fromfunction(_backend().PlmIndex, (lmax + 1, lmax + 1), dtype=int)


def lplm_d1(lmax, x):
    """Associated Legendre functions of the first kind and their derivatives.

    Requires the ``pygeoid[harmonics]`` extra.

    Parameters
    ----------
    lmax : int
        Maximum degree and order.
    x : float
        Input value.

    Returns
    -------
    Plm(x) : (lmax + 1, lmax + 1) array
        Values of Plm(x) for all orders and degrees.
    Plm_d(x) : {(lmax + 1, lmax + 1), None} array
        Values of Plm_d(x) for all orders and degrees.
        Will return None if `x` is very close or equal
        to -1 or 1.
    """
    if not (np.allclose(-1, x) or np.allclose(1, x)):
        index = _lplm_index(lmax)
        p, p_d1 = _backend().PlmBar_d1(lmax, x)
        return p[index], p_d1[index]
    else:
        p = lplm(lmax, x)
        return p, None


def lplm(lmax, x):
    """Associated Legendre functions of the first kind.

    Requires the ``pygeoid[harmonics]`` extra.

    Parameters
    ----------
    lmax : int
        Maximum degree and order of the Plm(x).
    x : float
        Input value.

    Returns
    -------
    Plm(x) : (lmax + 1, lmax + 1) array
        Values of Plm(x) for all orders and degrees.
    """
    return _backend().PlmBar(lmax, x)[_lplm_index(lmax)]
