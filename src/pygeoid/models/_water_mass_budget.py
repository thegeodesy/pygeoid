"""Mass represented by supplied equivalent-water cell samples."""

from dataclasses import dataclass
from math import fsum

import numpy as np
from thegeodesy import u

from ._basin_mean import _basin_mean
from ._model import _constant, _label

_DENSITY = u.kg / u.m**3


@dataclass(frozen=True, slots=True)
class _WaterMassBudget:
    """Represented mass and physical coverage of a water-height field.

    Parameters
    ----------
    mass : pint.Quantity or None
        Signed represented mass in kg; None if no area is observed.
    covered_area, requested_area : pint.Quantity
        Represented and requested areas in m².
    coverage : float
        The covered fraction of the requested area.
    density : pint.Quantity
        Explicit density used for the conversion, in kg/m³.
    cell_ids : tuple
        Original ordered physical cell identifiers.
    observed_cells : tuple of bool
        True for observed cells with positive requested area.
    source, density_identity, body, frame, epoch : str
        Supplied source and physical reference declarations.

    Notes
    -----
    The calculation uses supplied areas and fractional support, not a
    new spherical synthesis. Heights are signed equivalent-water
    thicknesses, not ellipsoidal or orthometric heights. A missing cell
    carries no observed mass; no zero or extrapolated value is inserted.
    """

    mass: u.Quantity | None
    covered_area: u.Quantity
    requested_area: u.Quantity
    coverage: float
    density: u.Quantity
    cell_ids: tuple
    observed_cells: tuple[bool, ...]
    source: str
    density_identity: str
    body: str
    frame: str
    epoch: str

    @classmethod
    def from_samples(
        cls,
        heights,
        areas,
        fractions,
        missing,
        *,
        density,
        cell_ids,
        source,
        density_identity,
        body,
        frame,
        epoch,
    ):
        """Integrate the represented area at explicit water density.

        Parameters
        ----------
        heights : pint.Quantity
            One signed equivalent-water thickness per physical cell.
        areas : pint.Quantity
            Cell areas; physical support is supplied, not inferred.
        fractions : array_like
            Fractional inclusion in [0, 1] for each cell.
        missing : array_like of bool
            True excludes an unavailable sample.
        density : pint.Quantity
            Positive scalar water density.
        cell_ids : sequence
            Ordered unique physical cell labels.
        source, density_identity, body, frame, epoch : str
            Explicit shared conventions and source identities.

        Returns
        -------
        _WaterMassBudget
            Integral of rho times water height over the represented
            fraction of the supplied area, plus coverage diagnostics.

        Examples
        --------
        >>> result = _WaterMassBudget.from_samples(
        ...     [2, np.nan]*u.m, [3, 4]*u.m**2, [1, .5],
        ...     [False, True], density=1000*_DENSITY,
        ...     cell_ids=("a", "b"), source="water", density_identity="rho",
        ...     body="B", frame="F", epoch="static")
        >>> float(result.mass.m_as(u.kg)), float(result.covered_area.m_as(u.m**2))
        (6000.0, 3.0)
        """
        for label in (source, density_identity, body, frame, epoch):
            _label(label)
        rho = _constant(density, _DENSITY)
        if isinstance(cell_ids, (str, bytes, set, frozenset, dict)):
            raise ValueError("Require ordered physical cell IDs")
        ids = tuple(cell_ids)
        if not isinstance(heights, u.Quantity):
            raise TypeError("Explicit water height units required")
        metres = heights.to(u.m)
        mean, coverage, area, _ = _basin_mean(
            metres,
            areas,
            fractions,
            missing,
            cell_ids=ids,
            minimum_coverage=0,
            retain_invalid=True,
        )
        weights = np.asarray(areas.m_as(u.m**2), dtype=float) * np.asarray(
            fractions, dtype=float
        )
        observed = (weights > 0) & ~np.asarray(missing)
        total = float(area.m_as(u.m**2)) + weights[np.asarray(missing)].sum()
        # Integrate the signed volumes directly. Normalising to a mean
        # first can erase a small residual between large opposing loads.
        mass = None
        if mean is not None:
            h = np.asarray(metres.magnitude, dtype=float)[observed]
            with np.errstate(over="ignore", invalid="ignore"):
                volumes = weights[observed] * h
            if not np.isfinite(volumes).all() or np.any((h != 0) & (volumes == 0)):
                raise ValueError("Unrepresentable cell volume")
            try:
                volume = fsum(volumes)
            except OverflowError as exc:
                raise ValueError("Unrepresentable water volume") from exc
            value = float(rho.magnitude) * volume
            if not np.isfinite(value) or (volume != 0 and value == 0):
                raise ValueError("Unrepresentable water mass")
            mass = value * u.kg
        return cls(
            mass,
            area,
            total * u.m**2,
            float(coverage),
            rho,
            ids,
            tuple(bool(x) for x in observed),
            source,
            density_identity,
            body,
            frame,
            epoch,
        )
