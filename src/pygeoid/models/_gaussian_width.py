"""ICGEM Gaussian transfer widths with explicit angular or metric units."""

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


def _gaussian_width(degrees, length, *, definition, radius=None):
    """Return sigma in radians and the transfer exp(−(sigma n)²/2).

    The width is six standard deviations, the wavelength at half transfer
    or the angular offset at half spatial response, respectively. See
    https://icgem.gfz.de/docs/GaussianFilter.pdf.
    """
    if hasattr(degrees, "units") or np.ma.is_masked(degrees):
        raise ValueError("Expected unmasked degree indices")
    n = np.asarray(degrees)
    if n.dtype.kind not in "iu" or np.any((n < 0) | (n > 2190)):
        raise ValueError("Unsupported degree")
    if definition not in ("6sigma", "halftransfer", "halfresponse"):
        raise ValueError("Unknown Gaussian length definition")
    if not isinstance(length, u.Quantity):
        raise TypeError("Explicit length units required")
    for value in (length, radius):
        if isinstance(value, u.Quantity) and (
            np.ma.is_masked(value.magnitude)
            or np.asarray(value.magnitude).dtype.kind not in "fiu"
        ):
            raise ValueError("Expected real unmasked lengths")
    if length.check("[length]"):
        r = np.asarray(magnitude_in(radius, u.m))
        if r.ndim or not np.isfinite(r) or r <= 0:
            raise ValueError("Expected positive scalar radius")
        phi = np.asarray(length.m_as(u.m)) / r
    else:
        if length.units not in (u.rad, u.deg, u.arcmin, u.arcsec):
            raise ValueError("Explicit angular or metric length required")
        if radius is not None:
            raise ValueError("Radius is only for metric length")
        phi = np.asarray(length.m_as(u.rad))
    if phi.ndim or not np.isfinite(phi) or phi < 0:
        raise ValueError("Invalid Gaussian length")
    divisor = {
        "6sigma": 6,
        "halftransfer": np.pi * np.sqrt(2 / np.log(2)),
        "halfresponse": np.sqrt(2 * np.log(2)),
    }[definition]
    sigma = float(phi / divisor)
    with np.errstate(over="ignore", under="ignore"):
        return sigma * u.rad, np.exp(-0.5 * (sigma * n) ** 2)
