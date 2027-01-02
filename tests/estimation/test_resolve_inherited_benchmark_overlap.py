"""Synthetic graph provenance; no geographical independence claim."""

import numpy as np
import pytest
from thegeodesy.metrology import Source

from pygeoid.estimation._benchmark_ancestry import _benchmark_ancestry


def row(key, station, parents=(), stratum="held", epoch=True):
    return key, station, parents, stratum, epoch, True, True


def test_shared_grandparents_station_aliases_and_stochastic_sources():
    train = [row("train", "S", ("p", "q"), "train")]
    val = [
        row("nested", "A", ("vbranch",)),
        row("remote", "S-old", ("remote-leaf",)),
        row("source", "B"),
        row("prior", "C", ("prior-alias",)),
        row("invalid", "D", epoch=None),
        row("distinct", "E"),
        row("wrong-stratum", "F", stratum="train"),
    ]
    graph = {
        "p": ("old", "only-train"),
        "q": ("old",),
        "vbranch": ("vchild",),
        "vchild": ("old-alias", "only-val"),
        "prior-parent": ("earlier",),
    }
    leaves = (
        "old",
        "only-train",
        "only-val",
        "remote-leaf",
        "source",
        "earlier",
        "invalid",
        "distinct",
        "wrong-stratum",
    )
    shared = Source("calibration", True)
    other = Source("calibration", True)
    sources = {r[0]: () for r in train + val}
    sources["train"] = sources["source"] = (shared,)
    sources["distinct"] = (other,)
    kw = dict(
        parent_graph=graph,
        leaves=leaves,
        aliases={
            "old-alias": "old-mid",
            "old-mid": "old",
            "S-old": "S",
            "prior-alias": "earlier",
        },
        prior_training=("prior-parent",),
        withheld_strata=("held", "train"),
        training_complete=True,
        stochastic_sources=sources,
    )
    result = _benchmark_ancestry(train, val, **kw)
    assert result.ids == tuple(r[0] for r in val)
    np.testing.assert_array_equal(
        result.eligible, [False, False, True, False, False, True, False]
    )
    assert result.reasons == (
        ("training overlap",),
        ("training overlap",),
        (),
        ("training overlap",),
        ("epoch unknown",),
        (),
        ("stratum not withheld",),
    )
    # Independent hand-enumerated graph closure: diamond p/q converges on old,
    # the validation path reaches old via a distinct child, plus an aliased site.
    assert result.training_evidence == {
        "train",
        "S",
        "p",
        "q",
        "old",
        "only-train",
        "prior-parent",
        "earlier",
    }
    assert result.validation_evidence[0] == {
        "nested",
        "A",
        "vbranch",
        "vchild",
        "old",
        "only-val",
    }
    assert result.training_overlap == (
        {"old"},
        {"S"},
        set(),
        {"earlier"},
        set(),
        set(),
        set(),
    )
    assert result.shared_sources == (set(), set(), {shared}, set(), set(), set(), set())
    # Reordering preserves identity and reasons; common stochastic calibration
    # does not imply that the underlying benchmark was used in training.
    reverse = _benchmark_ancestry(train, val[::-1], **kw)
    assert reverse.ids == result.ids[::-1]
    assert reverse.training_overlap == result.training_overlap[::-1]
    np.testing.assert_array_equal(reverse.eligible, result.eligible[::-1])
    unknown = _benchmark_ancestry(train, val, **(kw | {"training_complete": None}))
    assert not unknown.eligible.any()
    assert all("unknown training provenance" in why for why in unknown.reasons)


def test_explicit_leaves_and_record_aliases():
    kw = dict(
        parent_graph={"training": ("raw",)},
        leaves=("raw", "valid"),
        aliases={"raw-alias": "raw", "train-alias": "training"},
        withheld_strata=("held",),
        training_complete=True,
    )
    out = _benchmark_ancestry(
        [row("training", "S", ("raw",), "train")],
        [row("train-alias", "B", ("raw-alias",)), row("valid", "C")],
        **kw,
    )
    assert out.ids == ("train-alias", "valid")
    np.testing.assert_array_equal(out.eligible, [False, True])
    assert out.training_overlap[0] == {"training", "raw"}
    assert out.shared_sources is None


@pytest.mark.parametrize(
    "graph,leaves,aliases,match",
    [
        ({"p": ("p",)}, (), {}, "Cyclic"),
        ({"p": ("q",), "q": ("p",)}, (), {}, "Cyclic"),
        ({"p": ("lost",)}, (), {}, "Missing"),
        ({"p": ()}, (), {}, "declared leaf"),
        ({"p": ("q",)}, ("p", "q"), {}, "cannot have parents"),
        ({}, ("raw",), {"a": "b", "b": "a"}, "Cyclic"),
        ({"p": ("alias",)}, (), {"alias": "p"}, "Cyclic"),
        ({"p": ("raw",), "alias": ("raw",)}, ("raw",), {"alias": "p"}, "Duplicate"),
    ],
)
def test_invalid_graph_precedes_eligibility(graph, leaves, aliases, match):
    with pytest.raises(ValueError, match=match):
        _benchmark_ancestry(
            [],
            [],
            parent_graph=graph,
            leaves=leaves,
            aliases=aliases,
            withheld_strata=("held",),
            training_complete=True,
        )


def test_invalid_row_and_source_metadata():
    kw = dict(
        parent_graph={"r": ("p",)},
        leaves=("p", "q"),
        aliases={"p-alias": "p"},
        withheld_strata=("held",),
        training_complete=True,
    )
    with pytest.raises(ValueError, match="disagree"):
        _benchmark_ancestry([], [row("r", "C", ("q",))], **kw)
    with pytest.raises(ValueError, match="declared leaf"):
        _benchmark_ancestry([], [row("unlisted", "C")], **kw)
    with pytest.raises(ValueError, match="Missing"):
        _benchmark_ancestry([], [row("unlisted", "C", ("unlisted-parent",))], **kw)
    with pytest.raises(ValueError, match="Duplicate"):
        _benchmark_ancestry([], [row("p", "S"), row("p-alias", "T")], **kw)
    with pytest.raises(ValueError, match="source mapping"):
        _benchmark_ancestry([], [row("p", "S")], stochastic_sources={}, **kw)


def test_deep_chain_and_empty_training_boundary():
    graph = {n: (n - 1,) for n in range(1, 1100)}
    out = _benchmark_ancestry(
        [row("train", "T", (1099,), "train")],
        [row("test", "V", (0,))],
        parent_graph=graph,
        leaves=(0,),
        withheld_strata=("held",),
        training_complete=True,
    )
    assert out.training_overlap == ({0},)
    assert not out.eligible[0]
    empty = _benchmark_ancestry(
        [],
        [row("valid", "V")],
        parent_graph={},
        leaves=("valid",),
        withheld_strata=("held",),
        training_complete=True,
        stochastic_sources={"valid": ()},
    )
    assert empty.eligible[0]
    assert empty.shared_sources == (set(),)


@pytest.mark.parametrize("label", [" held", "held ", "unknown"])
def test_ambiguous_training_stratum_cannot_hide_shared_membership(label):
    with pytest.raises(ValueError, match="identity"):
        _benchmark_ancestry(
            [row("training", "A", stratum=label)],
            [row("validation", "B")],
            parent_graph={},
            leaves=("training", "validation"),
            withheld_strata=("held",),
            training_complete=True,
        )
