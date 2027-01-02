"""Geographic separation as an explicit validation eligibility criterion."""

from numbers import Integral
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import inverse_geodesic

from ._height_eligibility import _height_eligibility
from ._held_out_bias import _declared


class _GeographicHoldout(NamedTuple):
    ids: tuple
    eligible: np.ndarray
    reasons: tuple
    nearest_training_ids: tuple
    nearest_distance: u.Quantity


def _angles(sites, ids, reference):
    lat, lon = [], []
    for key in ids:
        position = sites.points[key].position
        if (
            position.ellipsoid != reference.ellipsoid
            or position.frame != reference.frame
            or position.epoch != reference.epoch
            or position.xyz.responses
        ):
            raise ValueError(
                "Require exact positions on a common surface, frame and epoch"
            )
        geodetic = position.geodetic
        lat.append(geodetic.latitude.nominal.m_as(u.rad))
        lon.append(geodetic.longitude.nominal.m_as(u.rad))
    return np.asarray(lat) * u.rad, np.asarray(lon) * u.rad


def _geographic_holdout(
    rows,
    training_sites,
    held_out_sites,
    *,
    training,
    withheld_strata,
    training_complete,
    minimum_distance,
    block_size=64,
):
    """Add a declared geographic buffer to the existing eligibility ledger.

    Parameters
    ----------
    rows : iterable
        Held-out eligibility rows, in the layout of _height_eligibility.
        Observation and station IDs must match the held-out geometry;
        return results in row order. Supply explicit, unpadded identities.
    training_sites, held_out_sites : FieldSites
        Supplied exact coordinates in one common body, reference surface,
        frame and coordinate epoch. A spherical surface gives great-circle
        distances; an oblate ellipsoid gives shortest geodesic distances.
        Heights are ignored for surface separation.
    training : iterable
        Additional training identities, including original and inherited
        dependencies. Supplied training evaluation and physical site IDs
        are also checked for overlap.
    withheld_strata : iterable
        Explicit withheld group labels.
    training_complete : bool or None
        Declaration of complete training lineage and geographic coverage.
        False or unknown remains ineligible, even when distance passes.
    minimum_distance : pint.Quantity
        Positive finite scalar length. A computed separation below this
        threshold is excluded; equality passes the distance criterion.
    block_size : int, optional
        Maximum number of points on either axis of each distance block.

    Returns
    -------
    _GeographicHoldout
        Row IDs, combined eligibility, distinct exclusion reasons, nearest
        training evaluation IDs and corresponding surface distances in
        metres. Exact ties retain first supplied training order.

    Notes
    -----
    This is a caller-declared geographic holdout, not an inferred
    decorrelation length or evidence of stochastic independence. Distance
    and identity overlap are checked separately, even on already excluded
    rows. No frame conversion, motion or height-dependent range is inferred.
    The comparison uses the computed distance without an extra tolerance.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> sphere = Ellipsoid("s", "Earth", 10*u.m, 0)
    >>> epoch = Epoch(2451545, scale="tt")
    >>> a = Position([10, 0, 0]*u.m, sphere, "F", epoch)
    >>> b = Position([0, 10, 0]*u.m, sphere, "F", epoch)
    >>> train = FieldSites({"a": Site("A", a)})
    >>> held = FieldSites({"b": Site("B", b)})
    >>> result = _geographic_holdout(
    ...     [("b", "B", (), "hold", True, True, True)], train, held,
    ...     training=(), withheld_strata=("hold",), training_complete=True,
    ...     minimum_distance=10*u.m)
    >>> result.eligible.tolist()
    [True]
    >>> result.nearest_distance.m_as(u.m).round(6).tolist()
    [15.707963]
    """
    if not isinstance(minimum_distance, u.Quantity):
        raise TypeError("Supply a minimum distance in length units")
    minimum = minimum_distance.m_as(u.m)
    if (
        np.ma.isMaskedArray(minimum)
        or np.ndim(minimum)
        or np.asarray(minimum).dtype.kind not in "fiu"
        or not np.isfinite(minimum)
        or minimum <= 0
        or isinstance(block_size, (bool, np.bool_))
        or not isinstance(block_size, Integral)
        or block_size <= 0
    ):
        raise ValueError("Require a positive finite scalar distance and block size")
    if (
        not isinstance(training_sites, FieldSites)
        or not isinstance(held_out_sites, FieldSites)
        or not training_sites.ids
        or not held_out_sites.ids
    ):
        raise ValueError("Require nonempty labelled training and held-out sites")

    rows = tuple(
        (key, site, _declared(parents), group, epoch, datum, covered)
        for key, site, parents, group, epoch, datum, covered in rows
    )
    for key, station, _, group, *_ in rows:
        _declared((key, station, group))
    ids = tuple(row[0] for row in rows)
    if set(ids) != set(held_out_sites.ids) or any(
        held_out_sites.points[row[0]].id != row[1] for row in rows
    ):
        raise ValueError("Held-out observation or station IDs disagree with geometry")
    train_ids = tuple(training_sites.ids)
    training = (
        _declared(training)
        | _declared(train_ids)
        | _declared(site.id for site in training_sites.points.values())
    )
    eligible, reasons = _height_eligibility(
        rows,
        training=training,
        withheld_strata=_declared(withheld_strata),
        training_complete=training_complete,
    )
    reference = training_sites.points[train_ids[0]].position
    train_lat, train_lon = _angles(training_sites, train_ids, reference)
    held_lat, held_lon = _angles(held_out_sites, ids, reference)

    nearest = np.full(len(ids), np.inf)
    indices = np.zeros(len(ids), dtype=int)
    for start in range(0, len(ids), block_size):
        h = slice(start, start + block_size)
        for offset in range(0, len(train_ids), block_size):
            t = slice(offset, offset + block_size)
            distances = inverse_geodesic(
                held_lat[h],
                held_lon[h],
                train_lat[t],
                train_lon[t],
                ellipsoid=reference.ellipsoid,
                pairing="cross",
            ).distance.m_as(u.m)
            if not np.isfinite(distances).all() or np.any(distances < 0):
                raise ValueError("Invalid surface separation")
            idx = np.argmin(distances, axis=1)
            minima = distances[np.arange(len(idx)), idx]
            better = minima < nearest[h]
            nearest[h][better] = minima[better]
            indices[h][better] = offset + idx[better]
    distant = nearest >= minimum
    reasons = tuple(
        reason if ok else reason + ("insufficient geographic separation",)
        for reason, ok in zip(reasons, distant, strict=True)
    )
    return _GeographicHoldout(
        ids,
        eligible & distant,
        reasons,
        tuple(train_ids[i] for i in indices),
        nearest * u.m,
    )
