"""Immutable split identities, provenance and exact prediction order."""

import pytest
from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

from pygeoid.estimation._validation_partition import (
    _validation_partition,
    _verify_validation_partition,
)


def fixture():
    rows = [
        ("left", "S1", ["ancestor1"], "A", True, True, True),
        ("right", "S2", ["ancestor2"], "B", True, True, True),
        ("ancestor-overlap", "S3", ["trained-parent"], "A", True, True, True),
        ("other-region", "S4", [], "train", True, True, True),
        ("manual", "S5", [], "B", True, True, True),
        ("unknown-epoch", "S6", [], "B", None, True, True),
    ]
    opts = dict(
        training=["trained-parent", "training-site"],
        withheld_strata=["A", "B"],
        training_complete=True,
        excluded={"manual": "quality check"},
    )
    return rows, opts


def prediction(ids=("left", "right"), mask=(False, False)):
    return ObservationVector(ids, Quantity.exact([1, 2] * u.m), mask)


def test_frozen_evidence_and_explicit_exclusions():
    rows, opt = fixture()
    p = _validation_partition(rows, **opt)
    assert p.validation_ids == ("left", "right")
    assert p.training == frozenset(("trained-parent", "training-site"))
    assert p.withheld_strata == frozenset(("A", "B"))
    assert dict(p.excluded) == {
        "ancestor-overlap": ("training overlap",),
        "other-region": ("stratum not withheld",),
        "manual": ("quality check",),
        "unknown-epoch": ("epoch unknown",),
    }
    v = prediction()
    assert _verify_validation_partition(p, rows, v, **opt) is v
    # Mutating original inputs cannot silently alter the frozen metadata.
    rows[0][2].append("trained-parent")
    opt["training"].append("new-training")
    opt["excluded"]["left"] = "later exclusion"
    assert p.rows[0][2] == frozenset(("ancestor1",))
    assert p.training == frozenset(("trained-parent", "training-site"))
    assert p.explicit_exclusions == (("manual", "quality check"),)
    with pytest.raises(ValueError, match="Changed validation"):
        _verify_validation_partition(p, rows, v, **opt)


def test_changed_membership_and_order_rejected_before_scoring():
    rows, opt = fixture()
    p = _validation_partition(rows, **opt)
    changed = rows.copy()
    changed[0] = (*rows[0][:3], "B", *rows[0][4:])
    # Both remain held and eligible, but exact group membership changed.
    assert _validation_partition(changed, **opt).validation_ids == p.validation_ids
    with pytest.raises(ValueError, match="group membership"):
        _verify_validation_partition(p, changed, prediction(), **opt)
    with pytest.raises(ValueError, match="reordered"):
        _verify_validation_partition(p, rows, prediction(("right", "left")), **opt)
    with pytest.raises(ValueError, match="identities"):
        _verify_validation_partition(p, rows, prediction(("left", "different")), **opt)
    with pytest.raises(ValueError, match="missing"):
        _verify_validation_partition(p, rows, prediction(mask=(False, True)), **opt)
    # Explicit caller-side ID alignment is acceptable and retains values.
    reordered = prediction(("right", "left"))
    aligned = reordered.take(p.validation_ids, require_all=True)
    checked = _verify_validation_partition(p, rows, aligned, **opt)
    assert checked.values.nominal.magnitude.tolist() == [2, 1]


def test_invalid_and_empty_validation_boundary():
    rows, opt = fixture()
    for changes in (
        {"training_complete": None},
        {"withheld_strata": []},
        {"excluded": {"undeclared": "reason"}},
        {"excluded": {"manual": ""}},
    ):
        with pytest.raises(ValueError):
            _validation_partition(rows, **(opt | changes))
    p = _validation_partition(
        rows, **(opt | {"excluded": {row[0]: "excluded" for row in rows}})
    )
    assert p.validation_ids == () and len(p.excluded) == len(rows)
    with pytest.raises(ValueError):
        _validation_partition(rows + [rows[0]], **opt)
