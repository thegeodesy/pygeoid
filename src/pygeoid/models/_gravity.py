"""Linear observation operators for gravity at distinct dated samples."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, field

from thegeodesy import u
from thegeodesy.analysis import ObservationOperator, ObservationRow
from thegeodesy.conventions import tide_system
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites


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
class GravityRow(ObservationRow):
    """One gravity or potential observation at one or more evaluation sites.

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
    >>> from pygeoid.models import GravityRow
    >>> GravityRow("difference", ("A","B"), (-1,1), ("first","last")).weights
    (-1.0, 1.0)
    """

    parents: tuple[str, ...]

    def __post_init__(self):
        ObservationRow.__post_init__(self)
        object.__setattr__(self, "parents", _ids(self.parents))

    @classmethod
    def mean(cls, terms, *, parents):
        """Construct a weighted mean with explicit gravity ancestry.

        Parameters
        ----------
        terms : mapping of str to float
            Signed weights keyed by evaluation ID. Totals within 1e-14
            of one are normalised before storage.
        parents : sequence of str
            Distinct identifiers of the contributing observations.

        Returns
        -------
        GravityRow
            Normalised site response with the ordered parent identifiers.

        Raises
        ------
        TypeError, ValueError
            For invalid weighting or missing or repeated identifiers.
        """
        row = ObservationRow.mean(terms)
        return cls(row.kind, row.samples, row.weights, parents)


@dataclass(frozen=True, slots=True, eq=False)
class _ObservationBlock:
    """Bind one physical observable to dated sites and labelled rows."""

    sites: FieldSites
    observations: ObservationVector
    rows: Mapping[str, GravityRow]
    tide_system: str
    correction_basis: str
    operator: ObservationOperator = field(init=False, repr=False)

    def _bind(self, unit):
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
        operator = ObservationOperator(self.sites.ids, rows)
        tide = tide_system(self.tide_system)
        if tide not in ("zero-tide", "mean-tide", "tide-free"):
            raise ValueError("Specify a recognised tide system")
        _ids((self.correction_basis,))
        object.__setattr__(self, "tide_system", tide)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "rows", operator.rows)
        object.__setattr__(
            self, "observations", ObservationVector(obs.ids, obs.values.to(unit))
        )


@dataclass(frozen=True, slots=True, eq=False)
class GravityObservations(_ObservationBlock):
    """Reduced gravity and the operator mapping field samples to those rows.

    Parameters
    ----------
    sites : thegeodesy.fields.FieldSites
        Physical evaluation points at the requested epochs.
    observations : ObservationVector
        Ordered values with acceleration units. Convert to µGal
        on construction. Every supplied row is active.
    rows : mapping of str to GravityRow
        One response per observation ID, using all and only the sites.
        The resulting ``operator`` maps site samples to observation order.
        Its sparse matrix acts on nominal design columns. Use
        ``operator.apply`` for measurements with signed shared responses.
        Use one observable, tide system and correction basis throughout.
        The operator preserves the supplied unit.
    tide_system, correction_basis : str
        Permanent tide convention and declared physical reduction. No
        further correction or conversion between tide systems is made.
    observable : {'gravity-magnitude', 'inward-radial-gravity', None}, optional
        Use ``'gravity-magnitude'`` for the magnitude along the plumb line,
        including centrifugal acceleration, with additive corrections.
        Use ``'inward-radial-gravity'`` for the component towards the body
        centre or its residual against a matching radial background.
        A declaration does not convert the measurements. Leave unspecified
        only for mathematical operations without a physical model.
    """

    observable: str | None = None

    def __post_init__(self):
        if self.observable is not None and (
            not isinstance(self.observable, str)
            or self.observable not in ("gravity-magnitude", "inward-radial-gravity")
        ):
            raise ValueError("Expected gravity magnitude or inward radial gravity")
        self._bind(u.uGal)


@dataclass(frozen=True, slots=True, eq=False)
class PotentialObservations(_ObservationBlock):
    """Gravitational potential or its residual on a common potential datum.

    Parameters
    ----------
    sites : thegeodesy.fields.FieldSites
        Ordered evaluation points at their coordinate epochs.
    observations : ObservationVector
        Unmasked values in m²/s² or equivalent units. Use the positive
        gravitational potential with zero at infinity, excluding rotation.
        For residuals subtract a matching background on that datum.
    rows : mapping of str to GravityRow
        One sampling row per observation ID, using all and only the sites.
        A directed difference is potential at the end minus potential
        at the start. Convert geopotential numbers to this convention
        and account for rotation before forming the observations.
    tide_system, correction_basis : str
        Permanent tide system and identifier of the physical reduction.

    Raises
    ------
    TypeError, ValueError
        For incompatible sites, units, rows or declarations.

    Notes
    -----
    Values are converted to m²/s². The ``operator`` maps site samples
    to observation order and preserves the signed source responses.
    """

    def __post_init__(self):
        self._bind(u.m**2 / u.s**2)
