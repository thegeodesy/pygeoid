"""Validate ordered monthly models without allocating a dense stack."""

from typing import NamedTuple

from thegeodesy.referencing import Epoch

from ._model import GravityModel, _range


def _monthly_stack(rows, *, min_degree, max_degree, complete):
    """Yield each label and validated model or explicit gap."""
    if complete is not True:
        raise ValueError("Require complete support declaration")
    _range(min_degree, max_degree, 0, 2190)
    seen = set()
    first = None
    for label, model in rows:
        if not isinstance(label, str) or not label.strip() or label in seen:
            raise ValueError("Invalid or repeated month label")
        seen.add(label)
        if model is not None:
            if (
                not isinstance(model, GravityModel)
                or model.frame is None
                or model.tide_system is None
                or (
                    model.source
                    and any("omitted" in note.lower() for note in model.source.notes)
                )
            ):
                raise ValueError("Unknown model convention or support")
            if first is None:
                first = model
            if any(
                getattr(model, k) != getattr(first, k)
                for k in (
                    "body",
                    "frame",
                    "tide_system",
                    "gm",
                    "radius",
                    "degree",
                    "first_degree",
                )
            ) or set(model.errors) != set(first.errors):
                raise ValueError("Inconsistent monthly models")
            model = model.select(min_degree=min_degree, max_degree=max_degree)
        yield label, model


class _DatedComparison(NamedTuple):
    label: str
    monthly_epoch: Epoch | None
    snapshot_epoch: Epoch | None
    monthly_solution: GravityModel | None
    instantaneous_snapshot: GravityModel | None
    monthly_spectrum: object | None
    instantaneous_spectrum: object | None


def _compare_dated_models(monthly, snapshots, *, min_degree, max_degree, complete):
    """Yield monthly/instantaneous power spectra on an explicit common band.

    Monthly rows are (label, effective epoch, model); snapshot rows are
    (label, epoch, kind, model) with kind 'instantaneous'. A gap uses None
    for model and epoch (and snapshot kind). Each side must explicitly
    declare the same labels; order is that of the monthly rows.

    Epochs must be scalar Epoch objects on the same declared scale.
    No midpoint, date rounding, calendar-month matching, interpolation
    or interval-mean equivalence is inferred. The models must already
    share reference constants, frame, body and permanent tide convention.
    """
    monthly = tuple(monthly)
    by_label = {}
    for label, epoch, kind, model in snapshots:
        if (
            not isinstance(label, str)
            or not label.strip()
            or label in by_label
            or (model is None and (kind is not None or epoch is not None))
            or (model is not None and kind != "instantaneous")
        ):
            raise ValueError("Invalid snapshot declaration")
        by_label[label] = epoch, model
    if set(by_label) != {label for label, _, _ in monthly}:
        raise ValueError("Explicit matching month labels required")

    def validate_epoch(epoch, model):
        if model is None:
            if epoch is not None:
                raise ValueError("Gap cannot have an effective epoch")
        elif not isinstance(epoch, Epoch) or epoch.shape != ():
            raise ValueError("Require scalar effective epoch")

    selected = _monthly_stack(
        ((label, model) for label, _, model in monthly),
        min_degree=min_degree,
        max_degree=max_degree,
        complete=complete,
    )
    for (label, epoch, month_model), (_, month_band) in zip(
        monthly, selected, strict=True
    ):
        instant, snapshot = by_label[label]
        validate_epoch(epoch, month_model)
        validate_epoch(instant, snapshot)
        if snapshot is not None:
            if (
                not isinstance(snapshot, GravityModel)
                or snapshot.frame is None
                or snapshot.tide_system is None
                or (
                    snapshot.source
                    and any("omitted" in note.lower() for note in snapshot.source.notes)
                )
            ):
                raise ValueError("Unknown snapshot convention or support")
            snapshot_band = snapshot.select(
                min_degree=min_degree, max_degree=max_degree
            )
        if month_model is None or snapshot is None:
            yield _DatedComparison(
                label, epoch, instant, month_model, snapshot, None, None
            )
            continue
        if epoch != instant:
            raise ValueError("Effective epochs differ")
        if any(
            getattr(month_model, key) != getattr(snapshot, key)
            for key in ("body", "frame", "tide_system", "gm", "radius")
        ):
            raise ValueError("Incompatible matched reference")
        yield _DatedComparison(
            label,
            epoch,
            instant,
            month_model,
            snapshot,
            month_band.degree_spectrum(),
            snapshot_band.degree_spectrum(),
        )
