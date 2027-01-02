"""Offline comparison preflight for independent pinned listing identities."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import GlobalModelSelection
from pygeoid.io._catalogue import Dataset
from pygeoid.io._catalogue_selection_set import _catalogue_selection_set


def pin(
    *,
    data=b"first",
    edition="v1",
    member=None,
    provider="P",
    model="M",
    ident="model.m",
):
    kind = "gfc" if member is None else "zip"
    url = f"https://example.invalid/source.{kind}"
    file = DatasetFile(
        ident, edition, f"file.{kind}", len(data), sha256(data).hexdigest(), url
    )
    dataset = Dataset(
        "synthetic",
        file,
        "gravity",
        "Synthetic fixture",
        provider,
        "citation",
        "terms",
        "digest evidence",
        "2026-12-31",
    )
    page = "https://example.invalid/catalogue"
    return GlobalModelSelection.from_listing(
        f'<a href="{url}">Model</a>',
        requested=page,
        final=page,
        history=[page],
        approved_origins=(),
        entries=[(model, kind, member, dataset)],
        model=model,
        edition=edition,
        representation=kind,
        member=member,
        provider=provider,
        catalogue_id=ident,
        sha256=file.sha256,
    )


def test_exact_order_and_separate_identity(monkeypatch):
    plain = pin()
    changed_edition = pin(edition="v2", data=b"changed")
    a = pin(member="nested/a.gfc")
    b = pin(member="nested/b.gfc", data=b"changed")
    case = pin(member="nested/A.gfc", data=b"changed")
    provider = pin(provider="Q", data=b"changed")
    other = pin(model="N", ident="model.n", data=b"changed")
    picks = (b, plain, changed_edition, a, provider, case, other, plain)

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected filesystem or acquisition")

    monkeypatch.setattr(Path, "open", fail)
    monkeypatch.setattr(Dataset, "verify_local", fail)
    monkeypatch.setattr(DatasetFile, "fetch", fail)
    result = _catalogue_selection_set(iter(picks))
    assert len(result) == len(picks)
    assert all(x is y for x, y in zip(result, picks, strict=True))
    assert _catalogue_selection_set([plain]) == (plain,)
    assert _catalogue_selection_set(reversed(picks)) == picks[::-1]


@pytest.mark.parametrize("member", [None, "nested/a.gfc"])
def test_conflicting_same_edition_and_member(member):
    first = pin(member=member)
    second = pin(member=member, data=b"other")
    # Distinct byte digests, although size and name match.
    assert first.dataset.file.size == second.dataset.file.size
    assert first.dataset.file.sha256 != second.dataset.file.sha256
    for values in (
        (first, second),
        (second, first),
        (first, pin(member=member, data=b"other", ident="changed.id")),
        (first, pin(member=member, data=b"other", model="ChangedLabel")),
    ):
        with pytest.raises(ValueError, match="Conflicting SHA-256"):
            _catalogue_selection_set(values)


def test_invalid_inputs():
    selected = pin()
    for invalid in ({selected}, {"model": selected}, "model", [selected.dataset]):
        with pytest.raises(TypeError):
            _catalogue_selection_set(invalid)
    with pytest.raises(ValueError, match="at least one"):
        _catalogue_selection_set([])
    for invalid in (
        replace(selected, member="x.gfc"),
        replace(selected, representation="zip"),
        replace(selected, listing_sha256="not-a-digest"),
        replace(selected, dataset=replace(selected.dataset, terms="")),
    ):
        with pytest.raises(ValueError):
            _catalogue_selection_set([selected, invalid])
