"""Transitive benchmark provenance and independent eligibility."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from ._height_eligibility import _height_eligibility, _identifier, _identities


class _BenchmarkAncestry(NamedTuple):
    ids: tuple
    eligible: np.ndarray
    reasons: tuple
    training_evidence: frozenset
    validation_evidence: tuple
    training_overlap: tuple
    shared_sources: tuple | None


def _identity(value):
    value = _identifier(value)
    if isinstance(value, str) and (
        value != value.strip() or value.casefold() in ("unknown", "unspecified", "none")
    ):
        raise ValueError("Missing or ambiguous benchmark identity")
    return value


def _resolve_aliases(aliases):
    if not isinstance(aliases, Mapping):
        raise ValueError("Expected an explicit alias mapping")
    links = {_identity(a): _identity(b) for a, b in aliases.items()}
    resolved = {}
    for alias in links:
        path = set()
        key = alias
        while key in links and key not in resolved:
            if key in path:
                raise ValueError("Cyclic benchmark alias")
            path.add(key)
            key = links[key]
        target = resolved.get(key, key)
        resolved.update(dict.fromkeys(path, target))

    def canonical(key):
        key = _identity(key)
        return resolved.get(key, key)

    return canonical


def _canonical_ids(values, canonical):
    if values is None:
        raise ValueError("Missing benchmark identities")
    return frozenset(canonical(key) for key in _identities(values))


def _closures(parent_graph, leaves, canonical):
    if not isinstance(parent_graph, Mapping):
        raise ValueError("Expected an explicit parent graph")
    leaf_ids = _canonical_ids(leaves, canonical)
    graph = {}
    for key, parents in parent_graph.items():
        key = canonical(key)
        if key in graph:
            raise ValueError("Duplicate parent graph identity after alias resolution")
        parent_ids = _canonical_ids(parents, canonical)
        if not parent_ids and key not in leaf_ids:
            raise ValueError("Parentless node must be a declared leaf")
        if parent_ids and key in leaf_ids:
            raise ValueError("Declared leaf cannot have parents")
        graph[key] = parent_ids
    closures = {key: frozenset((key,)) for key in leaf_ids}

    def resolve(key):
        # Iterative depth-first traversal, memoising complete subgraphs.
        active = set()
        stack = [(key, False)]
        while stack:
            node, expanded = stack.pop()
            if node in closures:
                continue
            if expanded:
                closures[node] = frozenset((node,)).union(
                    *(closures[parent] for parent in graph[node])
                )
                active.remove(node)
            else:
                if node in active:
                    raise ValueError("Cyclic benchmark parent graph")
                if node not in graph:
                    raise ValueError("Missing benchmark parent graph node")
                active.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent in graph[node])
        return closures[key]

    # Reject invalid graph components even when not selected by a benchmark.
    for key in graph:
        resolve(key)
    return resolve, graph, leaf_ids


def _resolved_rows(rows, canonical, resolve, graph, leaves):
    original, flattened, evidence = [], [], []
    keys = set()
    for key, station, parents, stratum, epoch, datum, covered in rows:
        canonical_key = canonical(key)
        canonical_station = canonical(station)
        if canonical_key in keys:
            raise ValueError("Duplicate benchmark observation after alias resolution")
        keys.add(canonical_key)
        ancestors = _canonical_ids(parents, canonical)
        if canonical_key in graph or canonical_key in leaves:
            if ancestors != graph.get(canonical_key, frozenset()):
                raise ValueError("Benchmark row and parent graph disagree")
            inherited = resolve(canonical_key)
        elif ancestors:
            inherited = frozenset().union(*(resolve(parent) for parent in ancestors))
        else:
            raise ValueError("Parentless benchmark row must be a declared leaf")
        original.append(key)
        flattened.append(
            (
                canonical_key,
                canonical_station,
                inherited,
                _identity(stratum),
                epoch,
                datum,
                covered,
            )
        )
        evidence.append(inherited | {canonical_key, canonical_station})
    return original, flattened, evidence


def _source_sets(stochastic_sources, keys):
    if stochastic_sources is None:
        return None
    if not isinstance(stochastic_sources, Mapping) or set(stochastic_sources) != keys:
        raise ValueError("Stochastic source mapping must cover the benchmark IDs")
    result = {}
    for key, sources in stochastic_sources.items():
        if sources is None or isinstance(sources, (str, bytes)):
            raise ValueError("Expected a collection of stochastic source identities")
        identities = frozenset(sources)
        if None in identities:
            raise ValueError("Missing stochastic source identity")
        result[key] = identities
    return result


def _benchmark_ancestry(
    training_rows,
    validation_rows,
    *,
    parent_graph,
    leaves,
    withheld_strata,
    training_complete,
    aliases=None,
    prior_training=(),
    stochastic_sources=None,
):
    """Resolve transitive benchmark overlap before independent eligibility.

    Parameters
    ----------
    training_rows, validation_rows : iterable
        Existing height eligibility rows: observation ID, station ID, direct
        parents, stratum, epoch compatibility, datum compatibility, coverage.
        Parentless observations must be declared leaves. If an observation is
        also a graph node, its direct parents must agree with the graph.
    parent_graph : mapping
        Evidence IDs to immediate parent IDs. All references must resolve;
        terminal IDs must be declared in leaves.
    leaves : iterable
        Explicit terminal evidence identities, not merely unknown parents.
    withheld_strata : iterable
        Explicit, unpadded identifiers of strata declared withheld.
    training_complete : bool or None
        Whether the supplied training lineage is complete. False or unknown
        prevents independent eligibility.
    aliases : mapping or None, optional
        Explicit evidence or station alias to canonical identity. Chains
        are resolved; no case folding or geographical matching is inferred.
    prior_training : iterable, optional
        Further model training evidence roots in the supplied graph.
    stochastic_sources : mapping or None, optional
        Original observation IDs to collections of shared stochastic source
        identities. This distinct namespace is not treated as training evidence
        or alias-resolved. None leaves common stochastic support unreported.

    Returns
    -------
    _BenchmarkAncestry
        Original validation IDs, eligibility, ordered exclusion reasons,
        canonical training and per-validation evidence, exact overlap sets
        and optional per-validation common stochastic-source sets.
        Eligibility does not assert statistical independence or unknown
        physical aliases. It is conditional on the supplied provenance.
    """
    canonical = _resolve_aliases({} if aliases is None else aliases)
    resolve, graph, leaf_ids = _closures(parent_graph, leaves, canonical)
    train_ids, train_rows, train_evidence = _resolved_rows(
        training_rows, canonical, resolve, graph, leaf_ids
    )
    ids, rows, evidence = _resolved_rows(
        validation_rows, canonical, resolve, graph, leaf_ids
    )
    training = frozenset().union(
        *train_evidence,
        *(resolve(key) for key in _canonical_ids(prior_training, canonical)),
    )
    # A stratum actually used for training is not withheld.
    withheld = _canonical_ids(withheld_strata, _identity) - {
        row[3] for row in train_rows
    }
    eligible, reasons = _height_eligibility(
        rows,
        training=training,
        withheld_strata=withheld,
        training_complete=training_complete,
    )
    sources = _source_sets(stochastic_sources, set(train_ids) | set(ids))
    shared = None
    if sources is not None:
        common = frozenset().union(*(sources[key] for key in train_ids))
        shared = tuple(common & sources[key] for key in ids)
    return _BenchmarkAncestry(
        tuple(ids),
        eligible,
        reasons,
        training,
        tuple(evidence),
        tuple(training & item for item in evidence),
        shared,
    )
