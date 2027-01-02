"""Typed angular density expansions on an explicitly declared sphere."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics

from ._density_field import _density_field
from ._model import _constant, _label
from ._surface_samples import _surface_samples


def _unit_scale(unit, target):
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected a density coefficient unit")
    scale = float(magnitude_in(1 * unit, target))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected finite positive density unit scale")
    return scale


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class DensityExpansion:
    """Describe angular density coefficients on a specified spherical surface.

    Parameters
    ----------
    coefficients : Harmonics
        Real, fully normalised 4 pi coefficients without Condon–Shortley
        phase, in density_unit. Signed density contrasts are permitted;
        the supplied C00 is retained.
    density_unit : pint.Unit
        Mass per volume or mass per area, consistent with kind.
    kind : {'volume', 'surface'}
        Volume density sampled on the reference sphere, or surface
        mass density. Neither represents a gravitational potential.
    body, origin, frame : str
        Reference body, declared centre of the reference sphere and
        orientation of the axes. No transformation is inferred.
    radius : pint.Quantity
        Positive scalar radius of the reference sphere about origin.
    normalisation : {'4pi'}
        Explicit declaration of the basis required by Harmonics.

    Notes
    -----
    No GM, radial density law, shell thickness, gravity or distinction
    between an absolute density and a contrast is inferred. The radius
    locates the sampled surface, not a scaling factor for the expansion.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.numerics import Harmonics
    >>> field = DensityExpansion(
    ...     coefficients=Harmonics([2.5], [0]), density_unit=u.g/u.cm**3,
    ...     kind="volume", body="Synthetic", origin="centre of figure",
    ...     frame="F", radius=2*u.km, normalisation="4pi")
    >>> result = field.evaluate([0]*u.deg, [0]*u.deg, ids=("a",),
    ...                         mask=[False], block_size=1)
    >>> round(float(result.mean.m_as(u.kg/u.m**3)), 8)
    2500.0
    """

    coefficients: Harmonics
    density_unit: u.Unit
    kind: str
    body: str
    origin: str
    frame: str
    radius: u.Quantity
    normalisation: str

    def __post_init__(self):
        if not isinstance(self.coefficients, Harmonics):
            raise TypeError("Expected density Harmonics, not a gravity model")
        if self.coefficients.degree > 2190:
            raise ValueError("Surface synthesis supports degrees through 2190")
        if not isinstance(self.kind, str) or self.kind not in ("volume", "surface"):
            raise ValueError("Specify volume or surface density")
        if not isinstance(self.normalisation, str) or self.normalisation != "4pi":
            raise ValueError("Declare phase-free 4pi normalisation")
        for label in (self.body, self.origin, self.frame):
            _label(label)
        object.__setattr__(self, "radius", _constant(self.radius, u.m))
        _unit_scale(self.density_unit, self._si_unit)

    @property
    def _si_unit(self):
        return u.kg / u.m ** (3 if self.kind == "volume" else 2)

    def with_unit(self, density_unit):
        """Convert the coefficient unit without changing the reference.

        Parameters
        ----------
        density_unit : pint.Unit
            Equivalent mass per volume or mass per area unit, matching
            the declared kind.

        Returns
        -------
        DensityExpansion
            Expansion in the requested unit with the same physical
            meaning and reference declarations.
        """
        _unit_scale(density_unit, self._si_unit)
        scale = _unit_scale(self.density_unit, density_unit)
        with np.errstate(over="raise", invalid="raise"):
            c = self.coefficients.cosine * scale
            s = self.coefficients.sine * scale
        if np.any((self.coefficients.cosine != 0) & (c == 0)) or np.any(
            (self.coefficients.sine != 0) & (s == 0)
        ):
            raise FloatingPointError("Density coefficient underflow")
        return replace(self, coefficients=Harmonics(c, s), density_unit=density_unit)

    def evaluate(self, latitude, longitude, *, ids, mask, block_size):
        """Sample the density on the declared sphere, in SI units.

        Parameters
        ----------
        latitude, longitude : pint.Quantity
            Paired geocentric latitudes and east longitudes in the
            declared frame about origin.
        ids : sequence of str
            Unique, ordered sample identities.
        mask : array_like of bool
            True marks a missing sample, not a zero density.
        block_size : int
            Maximum simultaneous sites during angular synthesis.

        Returns
        -------
        NamedTuple
            Sample identities, densities in kg/m³ or kg/m², missing
            mask, spherical mean (C00 in the same unit) and originating
            DensityExpansion with the physical reference.
        """
        if self.kind == "volume":
            ids, values, missing, _, _, _, mean = _density_field(
                self.coefficients,
                latitude,
                longitude,
                density_unit=self.density_unit,
                radius=self.radius,
                body=self.body,
                frame=self.frame,
                ids=ids,
                mask=mask,
                block_size=block_size,
            )
        else:
            ids, values, missing, mean = _surface_samples(
                self.coefficients,
                latitude,
                longitude,
                self.density_unit,
                self._si_unit,
                ids,
                mask,
                block_size,
            )
        return _DensitySamples(ids, values, missing, mean, self)


class _DensitySamples(NamedTuple):
    ids: tuple[str, ...]
    values: u.Quantity
    mask: np.ndarray
    mean: u.Quantity
    expansion: DensityExpansion
