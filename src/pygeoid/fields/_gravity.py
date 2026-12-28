"""Linear observation operators for gravity at distinct dated samples."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix
from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.metrology import Quantity, propagate


def _ids(items):
    if isinstance(items, str | Mapping | Set):
        raise TypeError("Supply ordered identifiers")
    keys = tuple(items)
    if not keys or any(not isinstance(k, str) or not k or k.strip() != k for k in keys):
        raise ValueError("Missing observation identifier")
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated observation identifier")
    return keys


@dataclass(frozen=True, slots=True)
class GravityRow:
    """One observation of downward gravity at one or more evaluation sites.

    Parameters
    ----------
    kind : {'absolute', 'difference', 'mean'}
        A single value, end minus start, or a fixed weighted sample.
    samples : sequence of str
        Evaluation IDs in coefficient order. Repeated visits to one physical
        mark have distinct IDs.
    weights : sequence of float
        Dimensionless coefficients. Use (1,) for an absolute value and
        (-1, 1) for a directed difference. Mean weights must sum to one.
    parents : sequence of str
        Acquisition or reading IDs contributing to the reduction. Several
        rows of a joint reduction may share observations.

    Examples
    --------
    >>> from pygeoid.fields import GravityRow
    >>> GravityRow("difference", ("A","B"), (-1,1), ("first","last")).weights
    (-1.0, 1.0)
    """

    kind: str
    samples: tuple[str, ...]
    weights: tuple[float, ...]
    parents: tuple[str, ...]

    def __post_init__(self):
        samples = _ids(self.samples)
        if isinstance(self.weights, Mapping | Set | str):
            raise TypeError("Supply ordered weights")
        weights = tuple(self.weights)
        if len(weights) != len(samples) or any(
            isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x)
            for x in weights
        ):
            raise ValueError("Supply a finite weight for each sample")
        weights = tuple(map(float, weights))
        if self.kind == "mean":
            if fsum(weights) != 1:
                raise ValueError("Mean weights must sum to one")
        elif weights != {"absolute": (1.0,), "difference": (-1.0, 1.0)}.get(self.kind):
            raise ValueError("Invalid gravity kind, weights or direction")
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "parents", _ids(self.parents))

    def _apply(self, q):
        if self.kind == "absolute":
            return q[0]
        if self.kind == "difference":
            return q[1] - q[0]
        # Centre before summing for unit gain on common signed responses.
        delta = q - q[0]
        change = fsum(
            w * v for w, v in zip(self.weights, delta.nominal.magnitude, strict=True)
        )
        return q[0] + propagate(change * u.uGal, (delta, np.asarray([self.weights])))


@dataclass(frozen=True, slots=True, eq=False)
class GravityObservations:
    """Reduced gravity and the operator mapping field samples to those rows.

    Parameters
    ----------
    sites : thegeodesy.fields.FieldSites
        Physical evaluation points at the requested epochs.
    observations : ObservationVector
        Ordered downward values with acceleration units. Convert to µGal
        on construction. Every supplied row is active.
    rows : mapping of str to GravityRow
        One response per observation ID, using all and only the sites.
    tide_system, correction_basis : str
        Permanent tide convention and declared physical reduction. No
        further correction or conversion between tide systems is made.
    observable : {'gravity-magnitude', None}, optional
        Declare gravity magnitude positive down along the plumb line,
        including centrifugal acceleration, with additive corrections.
        Leave unspecified for purely mathematical inputs such as residuals.
        Physical model comparisons require the explicit declaration.
    """

    sites: FieldSites
    observations: ObservationVector
    rows: Mapping[str, GravityRow]
    tide_system: str
    correction_basis: str
    observable: str | None = None

    def __post_init__(self):
        obs = self.observations
        if not isinstance(self.sites, FieldSites) or not isinstance(
            obs, ObservationVector
        ):
            raise TypeError("Supply field sites and an observation vector")
        if any(obs.mask) or set(self.rows) != set(obs.ids):
            raise ValueError("Supply one operator per active observation")
        rows = {key: self.rows[key] for key in obs.ids}
        if not all(isinstance(r, GravityRow) for r in rows.values()):
            raise TypeError("Expected gravity rows")
        if {k for r in rows.values() for k in r.samples} != set(self.sites.ids):
            raise ValueError("Check field samples against gravity rows")
        tide = tide_system(self.tide_system)
        if tide not in ("zero-tide", "mean-tide", "tide-free"):
            raise ValueError("Specify a recognised tide system")
        _ids((self.correction_basis,))
        if self.observable is not None and (
            not isinstance(self.observable, str)
            or self.observable != "gravity-magnitude"
        ):
            raise ValueError("Expected gravity magnitude")
        object.__setattr__(self, "tide_system", tide)
        object.__setattr__(self, "rows", MappingProxyType(rows))
        object.__setattr__(
            self, "observations", ObservationVector(obs.ids, obs.values.to(u.uGal))
        )

    @property
    def matrix(self):
        """Detached sparse design multiplier in observation and site order."""
        index = {key: j for j, key in enumerate(self.sites.ids)}
        weights, columns, pointers = [], [], [0]
        for row in self.rows.values():
            weights.extend(row.weights)
            columns.extend(index[k] for k in row.samples)
            pointers.append(len(weights))
        return csr_matrix(
            (weights, columns, pointers), shape=(len(self.rows), len(index))
        )

    def apply(self, downward):
        """Reduce field values and their signed uncertainty at the dated sites.

        Parameters
        ----------
        downward : ObservationVector
            One downward acceleration per site in exact evaluation order.
            The field must use the same direction, tide system and physical
            reductions as the observations.

        Returns
        -------
        ObservationVector
            Modelled values in µGal, in observation order. Subtraction from
            the measurements preserves covariance with shared model inputs.

        Raises
        ------
        ValueError
            For masked, missing or reordered field samples.
        """
        if (
            not isinstance(downward, ObservationVector)
            or downward.ids != self.sites.ids
            or any(downward.mask)
        ):
            raise ValueError("Expected unmasked gravity in site order")
        index = {key: i for i, key in enumerate(downward.ids)}
        values = downward.values.to(u.uGal)
        result = Quantity.stack(
            row._apply(values[[index[k] for k in row.samples]])
            for row in self.rows.values()
        )
        return ObservationVector(self.observations.ids, result)
