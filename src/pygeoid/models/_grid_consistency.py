"""Physical duplicate checks for a single labelled grid evaluation."""

from collections import Counter
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import LocalFrame, paired_sites
from thegeodesy.metrology import magnitude_in

from ._model_grid import _GridEvaluation


class _DuplicateGroup(NamedTuple):
    ids: tuple[str, ...]
    active_ids: tuple[str, ...]
    spreads: dict


class _GridConsistency(NamedTuple):
    groups: tuple[_DuplicateGroup, ...]
    maximum: dict


def _real(value, unit):
    raw = magnitude_in(value, unit)
    if np.ma.is_masked(raw) or np.asarray(raw).dtype.kind not in "fiu":
        raise ValueError("Expected real nominal values and explicit masks")
    return np.asarray(raw, dtype=float)


def _tolerance(value, unit):
    a = _real(value, unit)
    if a.shape or not np.isfinite(a) or a < 0:
        raise ValueError("Expected finite nonnegative scalar tolerance")
    return float(a)


def _grid_consistency(grid, *, potential_atol, acceleration_atol):
    """Check physical duplicate nodes within one labelled grid evaluation.

    Parameters
    ----------
    grid : _GridEvaluation
        One evaluated rectangular grid. Its declared geodetic coordinates,
        ellipsoidal heights, body, frame and epoch fix the support. The
        supplied longitude axis fixes the NED meridian even at exact poles.
    potential_atol, acceleration_atol : pint.Quantity
        Absolute potential (m²/s²) and Cartesian acceleration (m/s²)
        tolerances. No relative or spatial proximity tolerance is used.

    Returns
    -------
    _GridConsistency
        Original duplicate node IDs, active IDs and per-quantity absolute
        spreads. Maximum is keyed by gravitational potential, gravitational,
        centrifugal and total acceleration. A group with fewer than two
        active nodes, or a quantity with no compared group, has None spread.
        Vector spreads are maxima of component-wise Cartesian ranges.

    Notes
    -----
    Within the ordinary geodetic domain, labels coincide only at equal
    latitude and effective height, and equal east longitude modulo a full
    turn (longitude irrelevant at an exact pole). Longitude equivalence
    uses exact arithmetic on the shortest decimal spellings of the stored
    degree labels, avoiding wrap-induced differences for e.g. 0.1/360.1.
    No near-pole, height or spatial clustering is performed. Masked nodes
    remain in membership but cannot validate or conflict with an active
    value. Compare each physical channel separately; local vectors are
    first rotated back into the common body-fixed Cartesian frame using
    the existing LocalFrame operation. Ranges check every pair, not just
    one anchor. This is nominal consistency, not an uncertainty test or
    physical field validation. No input values are changed.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing import Epoch
    >>> from pygeoid.models import GlobalGravityModel
    >>> m = GlobalGravityModel(
    ...     name="Sphere", body="Earth", frame="F", tide_system="zero-tide",
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m,
    ...     coefficients=Harmonics([1],[0]))
    >>> g = m.evaluate_grid(
    ...     [0]*u.deg, [0,360]*u.deg, 0*u.m,
    ...     ellipsoid=Ellipsoid("S","Earth",2*u.m,0), frame="F",
    ...     epoch=Epoch(2451545,scale="tt"), tide_system="zero-tide",
    ...     mask=[[False,False]])
    >>> result = _grid_consistency(
    ...     g, potential_atol=1e-14*u.m**2/u.s**2,
    ...     acceleration_atol=1e-14*u.m/u.s**2)
    >>> result.groups[0].active_ids
    ('0', '1')
    """
    if not isinstance(grid, _GridEvaluation):
        raise TypeError("Expected one evaluated grid")
    potential_unit, acceleration_unit = u.m**2 / u.s**2, u.m / u.s**2
    p_tol = _tolerance(potential_atol, potential_unit)
    a_tol = _tolerance(acceleration_atol, acceleration_unit)
    y, x, h = (
        _real(grid.latitude, u.deg),
        _real(grid.longitude, u.deg),
        _real(grid.height, u.m),
    )
    mask = np.asarray(grid.mask)
    if (
        y.ndim != 1
        or x.ndim != 1
        or not y.size
        or not x.size
        or h.shape != (len(y), len(x))
        or np.any(abs(y) > 90)
        or not all(np.isfinite(a).all() for a in (y, x, h))
        or np.ma.is_masked(grid.mask)
        or mask.dtype != bool
        or mask.shape != h.shape
    ):
        raise ValueError("Invalid explicit grid support")
    names = (
        "gravitational_potential",
        "gravitational_acceleration",
        "centrifugal_acceleration",
        "total_acceleration",
    )
    units = (potential_unit, acceleration_unit, acceleration_unit, acceleration_unit)
    potential = _real(grid.gravitational_potential.nominal, potential_unit)
    if potential.shape != h.shape or not np.isfinite(potential[~mask]).all():
        raise ValueError("Invalid active potential samples")
    values = [potential.ravel()]
    for name in names[1:]:
        components = getattr(grid, name)
        if len(components) != 3:
            raise ValueError("Expected NED components")
        a = [_real(c.nominal, acceleration_unit) for c in components]
        if any(v.shape != h.shape or not np.isfinite(v[~mask]).all() for v in a):
            raise ValueError("Invalid active acceleration samples")
        values.append(np.column_stack([v.ravel() for v in a]))
    # Canonicalise declared meridians once per column. Pole grouping does
    # not erase the supplied meridian needed for its local vector basis.
    meridians = [Fraction(str(float(v))) % 360 for v in x]
    # Unique axes away from the poles cannot own a duplicate. Avoid a
    # dictionary entry for ordinary singleton grid nodes.
    latitude_count = Counter(map(float, y))
    longitude_count = Counter(meridians)
    groups = {}
    for i, j in np.ndindex(h.shape):
        pole = abs(y[i]) == 90
        if latitude_count[float(y[i])] == 1 and not (
            longitude_count[meridians[j]] > 1 or (pole and len(x) > 1)
        ):
            continue
        key = (float(y[i]), None if pole else meridians[j], float(h[i, j]))
        groups.setdefault(key, []).append(i * len(x) + j)
    maximum = dict.fromkeys(names)
    reports = []
    for members in groups.values():
        if len(members) < 2:
            continue
        group_ids = tuple(map(str, members))
        active = np.array([k for k in members if not mask.ravel()[k]], dtype=int)
        active_ids = tuple(map(str, active))
        spreads = dict.fromkeys(names)
        if len(active) >= 2:
            i, j = np.divmod(active, len(x))
            sites = paired_sites(
                active_ids,
                y[i] * u.deg,
                x[j] * u.deg,
                h[i, j] * u.m,
                ellipsoid=grid.ellipsoid,
                frame=grid.frame,
                epoch=grid.epoch,
            )
            transforms = np.array(
                [
                    LocalFrame(
                        p.position,
                        axes="NED",
                        pole_longitude=((x[jj] + 180) % 360 - 180) * u.deg
                        if abs(y[ii]) == 90
                        else None,
                    ).matrix.T
                    for p, ii, jj in zip(sites, i, j, strict=True)
                ]
            )
            for idx, (name, unit, array) in enumerate(
                zip(names, units, values, strict=True)
            ):
                chosen = array[active]
                if idx:
                    chosen = np.einsum("nij,nj->ni", transforms, chosen)
                with np.errstate(over="ignore", invalid="ignore"):
                    spread = float(
                        np.max(np.max(chosen, axis=0) - np.min(chosen, axis=0))
                    )
                if not np.isfinite(spread) or spread > (a_tol if idx else p_tol):
                    raise ValueError(
                        f"Conflicting duplicate {name} at IDs {active_ids}"
                    )
                spreads[name] = spread * unit
                if maximum[name] is None or spread > maximum[name].m_as(unit):
                    maximum[name] = spread * unit
        reports.append(_DuplicateGroup(group_ids, active_ids, spreads))
    return _GridConsistency(tuple(reports), maximum)
