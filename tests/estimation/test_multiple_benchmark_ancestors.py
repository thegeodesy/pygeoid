"""Explicit multiply linked benchmark provenance graph and ordering."""

import numpy as np
import pytest

from pygeoid.estimation._benchmark_ancestry import _benchmark_ancestry


def row(key, station, parents, stratum):
    return key, station, parents, stratum, True, True, True


GRAPH = {
    "diamond": ("branch-old", "right"),
    "branch-old": ("shared-root", "left-only"),
    "right": ("root-old", "right-only"),
    "validation-join": ("branch-current", "validation-leaf"),
    "unrelated-node": ("other-leaf",),
}
ALIASES = {"branch-old": "branch-current", "root-old": "shared-root"}
LEAVES = (
    "shared-root",
    "left-only",
    "right-only",
    "validation-leaf",
    "other-leaf",
    "independent",
)
TRAIN = (
    row("diamond", "T", ("right", "branch-current"), "training"),
    row("independent", "T2", (), "training"),
)
VALID = (
    row("validation-join", "V1", ("branch-old", "validation-leaf"), "held"),
    row("second-branch", "V2", ("right",), "held"),
    row("control", "V3", ("unrelated-node",), "held"),
)

# Independently enumerated canonical ancestor closures, not derived by
# walking the implementation's graph or comparing only a boolean.
EXPECTED_TRAINING = {
    "diamond",
    "T",
    "branch-current",
    "right",
    "shared-root",
    "left-only",
    "right-only",
    "independent",
    "T2",
}
EXPECTED_EVIDENCE = {
    "validation-join": {
        "validation-join",
        "V1",
        "branch-current",
        "shared-root",
        "left-only",
        "validation-leaf",
    },
    "second-branch": {"second-branch", "V2", "right", "shared-root", "right-only"},
    "control": {"control", "V3", "unrelated-node", "other-leaf"},
}
EXPECTED_OVERLAP = {
    "validation-join": {"branch-current", "shared-root", "left-only"},
    "second-branch": {"right", "shared-root", "right-only"},
    "control": set(),
}


@pytest.mark.parametrize("reverse_graph", [False, True])
@pytest.mark.parametrize("reverse_parents", [False, True])
@pytest.mark.parametrize("reverse_rows", [False, True])
def test_diamond_with_renamed_internal_parent_and_disconnected_control(
    reverse_graph, reverse_parents, reverse_rows
):
    entries = list(GRAPH.items())
    if reverse_graph:
        entries.reverse()
    graph = {
        key: parents[::-1] if reverse_parents else parents for key, parents in entries
    }
    train = TRAIN[::-1] if reverse_rows else TRAIN
    validation = VALID[::-1] if reverse_rows else VALID
    result = _benchmark_ancestry(
        train,
        validation,
        parent_graph=graph,
        leaves=LEAVES[::-1] if reverse_graph else LEAVES,
        aliases=dict(reversed(tuple(ALIASES.items()))) if reverse_parents else ALIASES,
        withheld_strata=("held",),
        training_complete=True,
    )
    keys = tuple(r[0] for r in validation)
    assert result.ids == keys
    assert result.training_evidence == EXPECTED_TRAINING
    assert result.validation_evidence == tuple(EXPECTED_EVIDENCE[k] for k in keys)
    assert result.training_overlap == tuple(EXPECTED_OVERLAP[k] for k in keys)
    np.testing.assert_array_equal(result.eligible, [k == "control" for k in keys])
    assert result.reasons == tuple(
        () if k == "control" else ("training overlap",) for k in keys
    )
    assert result.shared_sources is None


@pytest.mark.parametrize("disconnected", [False, True])
@pytest.mark.parametrize("reverse_graph", [False, True])
def test_cycle_in_or_outside_referenced_diamond_rejected(disconnected, reverse_graph):
    if disconnected:
        # Even a disconnected cyclic component is invalid provenance;
        # the legitimate disconnected control remains an acyclic graph.
        graph = GRAPH | {"loop-a": ("loop-b",), "loop-b": ("loop-old",)}
        aliases = ALIASES | {"loop-old": "loop-a"}
    else:
        graph = GRAPH | {"right": ("root-old", "diamond")}
        aliases = ALIASES
    if reverse_graph:
        graph = dict(reversed(tuple(graph.items())))
    with pytest.raises(ValueError, match="Cyclic benchmark parent graph"):
        _benchmark_ancestry(
            TRAIN,
            VALID,
            parent_graph=graph,
            leaves=LEAVES,
            withheld_strata=("held",),
            aliases=aliases,
            training_complete=True,
        )
