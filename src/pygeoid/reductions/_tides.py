"""Simultaneous geometric gravity tides in terrestrial axes."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

import numpy as np
from thegeodesy import u
from thegeodesy.celestial import BodyPositions, body_positions
from thegeodesy.conventions import de440
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites
from thegeodesy.gravity import sample_tide
from thegeodesy.referencing import EarthOrientation, Epoch


@dataclass(frozen=True, slots=True, eq=False)
class TideReduction:
    """Record the dated geometry and signed change to delivered gravity.

    Source and target positions retain the selected bodies, ephemeris,
    time scales and orientation grids. Effects are positive inwards.
    All output vectors retain the delivered order, mask and acceleration
    unit. For removal the target, its positions and its effect are absent.
    Add ``signed_term`` to ``delivered`` to obtain ``result``.
    """

    delivered: ObservationVector
    source: FieldSites
    target: FieldSites | None
    already_applied: ObservationVector | None
    gravimetric_factor: float
    source_positions: BodyPositions
    target_positions: BodyPositions | None
    source_effect: ObservationVector
    target_effect: ObservationVector | None
    signed_term: ObservationVector
    result: ObservationVector


def _check_rows(rows):
    if not isinstance(rows, ObservationVector):
        raise TypeError("Expected an ObservationVector")
    if not rows.values.nominal.is_compatible_with(u.m / u.s**2):
        raise ValueError("Expected acceleration units")


def _gm(name):
    # PLAN94 represents the outer planets and Mars by system barycentres.
    if name in ("mars", "jupiter", "saturn", "uranus", "neptune"):
        name += "_system"
    return getattr(de440, "GM_" + name)


def tide_reduction(
    delivered: ObservationVector,
    source: FieldSites,
    *,
    target: FieldSites | None = None,
    already_applied: ObservationVector | None = None,
    ephemeris: str,
    ut1: EarthOrientation,
    pole: EarthOrientation,
    bodies: str | Sequence[str] = ("moon", "sun"),
    gravimetric_factor: float = 1.1563,
) -> TideReduction:
    r"""Remove or replace the instantaneous inward gravity tide offline.

    Parameters
    ----------
    delivered : ObservationVector
        One gravity acceleration per observation, including masked rows.
    source : FieldSites
        Earth positions in ITRS Cartesian axes at observation epochs.
        Site radii must be smaller than every selected body distance.
        Evaluation IDs must match the delivered IDs in order.
    target : FieldSites, optional
        Same IDs and axes at the desired sites and epochs. Omit to remove.
    already_applied : ObservationVector, optional
        Signed accelerations previously added, with identical IDs, order
        and mask. Omission assumes raw gravity.
    ephemeris : {'erfa'}
        Analytical ephemeris from 1950-01-01 inclusive to 2050-01-01
        exclusive in TT.
    ut1, pole : EarthOrientation
        Local rotation and polar motion grids covering every epoch.
    bodies : str or sequence of str, optional
        Distinct names accepted by `thegeodesy.celestial.body_positions`.
        Default Moon and Sun.
    gravimetric_factor : float, optional
        Positive exact dimensionless multiplier, 1.1563 for historical
        comparison. Use 1 for the direct tide.

    Returns
    -------
    TideReduction
        Inputs, geometry, inward effects, signed term and corrected rows
        in the delivered unit. The term is target effect (zero for removal)
        minus source effect minus the correction previously added.

    Raises
    ------
    TypeError, ValueError
        For incompatible rows, sites, model inputs or missing coverage.
    FloatingPointError
        If the field calculation overflows or underflows.

    Notes
    -----
    Let :math:`s` denote the tide at the observation, :math:`a` the signed
    amount already added to raw gravity and :math:`b` the tide wanted at
    the target. Add :math:`b-s-a` to delivered gravity. An earlier removal
    :math:`a=-s` leaves only :math:`b` to add. Compute in the original
    unit of the observation model before converting to the display unit
    so that common uncertainty sources can cancel.

    For body distance :math:`D`, site radius :math:`r \ll D` (both metres)
    and included angle :math:`\psi`, the quadratic term in the expansion
    of :math:`GM / \sqrt{D^2 - 2Dr\cos\psi + r^2}` is
    :math:`V=GM r^2(3\cos^2\psi-1)/(2D^3)` in m²/s². At fixed direction
    it scales as r², so inward acceleration is
    :math:`-\delta\partial_r V=-2\delta V/r` in m/s². Both V and r
    contribute to first-order position uncertainty.

    Use simultaneous geometric vectors and the TDB-compatible gravitational
    parameters from `thegeodesy.conventions.de440` [1]_ (system values for
    Mars and the outer planets), without relativistic rescaling.
    Treat epochs, orientation and body geometry as exact. The constant
    factor approximates the response. No light time, higher degrees,
    loading, station motion, instrument averaging or permanent tide
    conversion is modelled. Removing the full tide also removes its
    permanent part.

    References
    ----------
    .. [1] Park, R. S. et al. (2021). The JPL Planetary and Lunar Ephemerides
       DE440 and DE441. The Astronomical Journal, 161, 105, Table 2.
       https://doi.org/10.3847/1538-3881/abd414

    Examples
    --------
    Use synthetic midnight records and remove the tide at one point.

    >>> from thegeodesy.data import IERSTable, ObservationVector
    >>> from thegeodesy.fields import FieldSites
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.referencing import EarthOrientation, Epoch
    >>> from pygeoid import u
    >>> from pygeoid.reductions import tide_reduction
    >>> flags = ["B"] * 2
    >>> table = IERSTable("IERS B", "synthetic", "0"*64, [59000, 59001],
    ...                   [0.1]*2, [0.2]*2, [-0.3]*2, flags, flags)
    >>> earth = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> t = Epoch.from_mjd(59000.5, scale="utc")
    >>> p = Position([6371, 0, 0]*u.km, earth, "ITRS", t)
    >>> sites = FieldSites({"a": Site("pier", p)})
    >>> g = ObservationVector(sites.ids, Quantity.exact([9.8]*u.m/u.s**2))
    >>> reduction = tide_reduction(g, sites, ephemeris="erfa",
    ...     ut1=EarthOrientation(table), pole=EarthOrientation(table, component="pole"))
    >>> again = tide_reduction(reduction.result, sites, ephemeris="erfa",
    ...     ut1=EarthOrientation(table), pole=EarthOrientation(table, component="pole"),
    ...     already_applied=reduction.signed_term)
    >>> again.signed_term.values.nominal.m_as(u.uGal).tolist()
    [0.0]
    """
    _check_rows(delivered)
    if already_applied is not None:
        _check_rows(already_applied)
        if (
            already_applied.ids != delivered.ids
            or already_applied.mask != delivered.mask
        ):
            raise ValueError("Prior correction IDs and mask must match delivered rows")
    if not isinstance(gravimetric_factor, Real) or isinstance(gravimetric_factor, bool):
        raise ValueError("Expected a finite positive gravimetric factor")
    factor = float(gravimetric_factor)
    if not isfinite(factor) or factor <= 0:
        raise ValueError("Expected a finite positive gravimetric factor")

    unit = delivered.values.original_unit
    display = delivered.values.nominal.units

    def rows(values):
        return replace(delivered, values=values.to(display))

    def evaluate(sites):
        if not isinstance(sites, FieldSites):
            raise TypeError("Expected dated FieldSites")
        if sites.ids != delivered.ids:
            raise ValueError("Site IDs must match delivered rows in order")
        if sites.body != "Earth" or sites.frame != "ITRS":
            raise ValueError("Expected Earth sites in ITRS")

        # TT gives a uniform scale across UTC leap seconds. Keep both parts.
        tt = [epoch.to_scale("tt") for epoch in sites.epochs]
        epochs = Epoch([t.jd1 for t in tt], [t.jd2 for t in tt], scale="tt")
        positions = body_positions(
            epochs, bodies, ephemeris=ephemeris, frame="terrestrial", ut1=ut1, pole=pole
        )
        radii = sites.radii
        radius = radii.nominal.m_as(u.m)
        for name, vector in positions.vectors.items():
            if np.any(radius >= np.linalg.norm(vector.m_as(u.m), axis=-1)):
                raise ValueError(
                    f"Site radius must be less than the distance to {name}"
                )

        sources = {k: (v, _gm(k)) for k, v in positions.vectors.items()}
        field = sample_tide(sites, sources, body="Earth", frame="ITRS")
        potential = field.samples.rows.values
        # Form the effect and its negative on the same unit basis. A
        # second conversion path can leave a non-zero unknown response.
        effect = (potential / radii).to(unit) * (-2 * factor)
        return positions, effect

    source_positions, source_effect = evaluate(source)
    target_positions = target_effect = None
    change = -source_effect
    if already_applied is not None:
        change = change - already_applied.values.to(unit)
    if target is not None:
        target_positions, target_effect = evaluate(target)
        change = change + target_effect

    return TideReduction(
        delivered,
        source,
        target,
        already_applied,
        factor,
        source_positions,
        target_positions,
        rows(source_effect),
        None if target_effect is None else rows(target_effect),
        rows(change),
        rows(delivered.values.to(unit) + change),
    )
