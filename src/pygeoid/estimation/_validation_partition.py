"""Immutable validation membership and prediction-order checks."""

from collections.abc import Mapping, Set
from typing import NamedTuple

from thegeodesy.data import ObservationVector

from ._height_eligibility import _confirmed, _height_eligibility
from ._held_out_bias import _declared


class _ValidationPartition(NamedTuple):
    rows: tuple
    training: frozenset
    withheld_strata: frozenset
    explicit_exclusions: tuple
    validation_ids: tuple
    excluded: tuple


def _validation_partition(
    rows, *, training, withheld_strata, training_complete, excluded
):
    """Freeze an explicit independent validation partition before scoring.

    Parameters
    ----------
    rows : iterable
        Existing seven-field provenance rows (observation ID, station ID,
        ancestor IDs, region, epoch_ok, datum_ok, covered). Original row
        order is the declared validation order.
    training : iterable
        Actual training IDs, including original and inherited evidence.
    withheld_strata : iterable
        Explicit held regions.
    training_complete : bool
        Must be True: unknown training lineage cannot qualify a partition.
    excluded : mapping
        Additional observation IDs to nonempty reason strings. Supply an
        empty mapping if there are no further exclusions.

    Returns
    -------
    _ValidationPartition
        Immutable rows, training and held-region sets, explicit exclusions,
        ordered eligible IDs and excluded IDs with all reasons.

    Notes
    -----
    Eligibility uses the existing height provenance checks. Unknown
    epoch/datum/coverage remains excluded, not false evidence of
    independence. Ancestors and training evidence are unordered identities;
    row and prediction order are significant. The partition contains
    no model values or serialisation and performs no fitting or scoring.

    Examples
    --------
    >>> rows = [("a","s",[],"held",True,True,True)]
    >>> pin = _validation_partition(rows, training=(), withheld_strata=["held"],
    ...     training_complete=True, excluded={})
    >>> pin.validation_ids
    ('a',)
    """
    if training_complete is not True or training is None or withheld_strata is None:
        raise ValueError("Expected complete explicit training and held-region evidence")
    train, held = frozenset(_declared(training)), frozenset(_declared(withheld_strata))
    if not held or not isinstance(excluded, Mapping):
        raise ValueError("Expected held regions and explicit exclusion mapping")
    if isinstance(rows, (Mapping, Set, str, bytes)):
        raise ValueError("Expected ordered observation rows")
    frozen = []
    for key, station, ancestors, region, epoch, datum, coverage in rows:
        _declared((key, station, region))
        if not isinstance(key, str) or ancestors is None:
            raise ValueError("Require labelled observation and explicit ancestry")
        flags = tuple(
            None if f is None else _confirmed(f) for f in (epoch, datum, coverage)
        )
        frozen.append((key, station, frozenset(_declared(ancestors)), region, *flags))
    frozen = tuple(frozen)
    ids = tuple(row[0] for row in frozen)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique nonempty observation identities")
    if set(excluded) - set(ids) or any(
        not isinstance(reason, str) or not reason.strip() or reason != reason.strip()
        for reason in excluded.values()
    ):
        raise ValueError("Invalid explicit observation exclusions")
    eligible, reasons = _height_eligibility(
        frozen,
        training=train,
        withheld_strata=held,
        training_complete=True,
    )
    explicit = tuple((k, excluded[k]) for k in ids if k in excluded)
    validation, rejected = [], []
    for key, ok, why in zip(ids, eligible, reasons, strict=True):
        if key in excluded:
            why += (excluded[key],)
        if ok and key not in excluded:
            validation.append(key)
        else:
            rejected.append((key, why))
    return _ValidationPartition(
        frozen, train, held, explicit, tuple(validation), tuple(rejected)
    )


def _verify_validation_partition(
    partition,
    rows,
    prediction,
    *,
    training,
    withheld_strata,
    training_complete,
    excluded,
):
    """Verify frozen membership and exact prediction ID order before scoring.

    Prediction must be an ObservationVector on exactly the eligible IDs
    in their frozen order. If another order is intended, the caller must
    explicitly realign by ID before verification. A new missing prediction
    alters the scoring support and cannot satisfy the saved partition.
    Return the unchanged prediction on success; no numerical score is
    computed and no unlabelled positional realignment is attempted.
    """
    if not isinstance(partition, _ValidationPartition):
        raise TypeError("Expected saved immutable validation partition")
    current = _validation_partition(
        rows,
        training=training,
        withheld_strata=withheld_strata,
        training_complete=training_complete,
        excluded=excluded,
    )
    if current != partition:
        raise ValueError("Changed validation partition or group membership")
    if not isinstance(prediction, ObservationVector):
        raise TypeError("Expected labelled prediction ObservationVector")
    if set(prediction.ids) != set(partition.validation_ids):
        raise ValueError("Prediction identities differ from frozen validation support")
    if prediction.ids != partition.validation_ids:
        raise ValueError("Prediction IDs reordered relative to frozen partition")
    if any(prediction.mask):
        raise ValueError("Prediction has missing frozen validation support")
    return prediction
