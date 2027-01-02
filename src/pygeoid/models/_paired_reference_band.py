"""Common physical expansion band with explicit coefficient availability."""

from collections.abc import Mapping, Set
from dataclasses import dataclass

import numpy as np
from thegeodesy.numerics import harmonic_size

from ._model import GravityModel, _range
from ._model_pair import _ComparisonSpecification, _specified_pair
from ._operator_support import _mask


@dataclass(frozen=True, slots=True, eq=False)
class _PairedReferenceBand:
    """Retain both original models and their common physical expansion band.

    Attributes
    ----------
    specification : _ComparisonSpecification
        Explicit common expansion constants, degree band, physical
        conventions and reference geometry.
    original, aligned : tuple of GravityModel
        Left and right before and after existing band selection and
        reference scaling. Each retains its complete source identity and
        separate available marginal error channels.
    degree_zero : {'include', 'exclude'}
        Explicit degree-zero treatment. No unit monopole is substituted.
    masked : tuple
        Two pairs of original packed cosine/sine missing flags (True means
        unavailable). Retained as immutable tuples, in original input order.
    """

    specification: _ComparisonSpecification
    original: tuple[GravityModel, GravityModel]
    aligned: tuple[GravityModel, GravityModel]
    degree_zero: str
    masked: tuple


def _paired_reference_band(
    left, right, specification, *, reference_ellipsoid, degree_zero, masked
):
    r"""Select and rescale a declared band with complete physical support.

    Parameters
    ----------
    left, right : GravityModel
        Original static coefficient models. No relative choice of GM or
        radius is inferred from their order.
    specification : _ComparisonSpecification
        Explicit common reference, conventions and integer degree band.
        Completeness remains a caller declaration for the selected band.
    reference_ellipsoid : Ellipsoid
        Independently declared common reference geometry.
    degree_zero : {'include', 'exclude'}
        Include requires that the selected band begins at zero and that
        C00 is available in both inputs. Exclude requires a positive lower
        degree; the original degree-zero values remain in `original`.
    masked : iterable
        Ordered pairs (cosine mask, sine mask), one per original model.
        Each mask has one Boolean per original packed coefficient including
        structural zonal sine slots. True means unavailable; a numerical
        zero is not by itself missing. A masked active term anywhere in
        the selected band refuses comparison. Missing terms outside that
        band remain documented, not restored by the selection.

    Returns
    -------
    _PairedReferenceBand
        Original and aligned models, physical reference, explicit degree-zero
        policy and immutable original availability evidence.

    Notes
    -----
    For each retained real fully normalised coefficient of degree n, the
    existing scaling multiplies by
    :math:`(GM_{old}/GM_{new})(R_{old}/R_{new})^n` to preserve its exterior
    potential. The same positive factor scales marginal standard errors;
    no covariance or independence is inferred. Zonal sine slots do not
    contribute to a real spherical harmonic field, so their masks do not
    remove a physical degree. No missing coefficient is filled, and no
    tide, datum, coordinate or normalisation conversion is inferred.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from pygeoid.models import GravityModel
    >>> a = GravityModel(name="A", body="Earth", frame="F",
    ...     tide_system="zero-tide", gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([1, 2, 3], [0, 0, 4]))
    >>> e = Ellipsoid("S", "Earth", 2*u.m, 0)
    >>> spec = _ComparisonSpecification(a.gm, 1*u.m, "Earth", "F",
    ...     "zero-tide", "4pi", 1, 1, e, (True, True))
    >>> result = _paired_reference_band(a, a, spec, reference_ellipsoid=e,
    ...     degree_zero="exclude", masked=(([False]*3, [False]*3),)*2)
    >>> result.aligned[0].coefficients.cosine.tolist()
    [0.0, 4.0, 6.0]
    >>> result.original[0] is a
    True
    """
    if not isinstance(specification, _ComparisonSpecification) or not all(
        isinstance(m, GravityModel) for m in (left, right)
    ):
        raise TypeError("Expected gravity models and explicit comparison specification")
    lo, hi = specification.min_degree, specification.max_degree
    if not isinstance(degree_zero, str) or degree_zero not in ("include", "exclude"):
        raise ValueError("Explicit degree-zero policy required")
    if (degree_zero == "include") != (lo == 0):
        raise ValueError("Degree-zero policy conflicts with comparison band")
    if isinstance(masked, (str, bytes, Mapping, Set)):
        raise ValueError("Expected ordered original coefficient masks")
    masks = tuple(masked)
    if len(masks) != 2:
        raise ValueError("Expected one mask pair per original model")
    original_masks = []
    for model, pair in zip((left, right), masks, strict=True):
        _range(lo, hi, model.first_degree, model.degree)
        if isinstance(pair, (str, bytes, Mapping, Set)):
            raise ValueError("Expected original cosine and sine masks in order")
        pair = tuple(pair)
        if len(pair) != 2 or any(hasattr(flags, "units") for flags in pair):
            raise ValueError("Expected two numerical Boolean masks")
        c, s = (_mask(flags, harmonic_size(model.degree)) for flags in pair)
        # Packed degree band, with the structurally inactive S(n,0) removed.
        start = harmonic_size(int(lo) - 1) if lo else 0
        stop = harmonic_size(int(hi))
        active_sine = s[start:stop].copy()
        n = np.arange(int(lo), int(hi) + 1)
        active_sine[n * (n + 1) // 2 - start] = False
        if c[start:stop].any() or active_sine.any():
            raise ValueError("Masked physical term in selected comparison band")
        original_masks.append((tuple(map(bool, c)), tuple(map(bool, s))))
    spec, original, aligned = _specified_pair(
        left, right, specification, reference_ellipsoid=reference_ellipsoid
    )
    return _PairedReferenceBand(
        spec, original, aligned, degree_zero, tuple(original_masks)
    )
