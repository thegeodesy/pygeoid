from dataclasses import replace
from hashlib import sha256

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._icgem_selection import _select_icgem


def dataset(provider="P", edition="v1", data=b"abc", terms="Synthetic terms"):
    f = DatasetFile(
        "model.X",
        edition,
        "same.gfc",
        len(data),
        sha256(data).hexdigest(),
        "https://example.invalid/file",
    )
    return Dataset(
        "synthetic",
        f,
        "gravity",
        "model",
        provider,
        "Synthetic citation",
        terms,
        "Synthetic digest",
        "2026-12-31",
    )


def test_exact_selection(monkeypatch):
    from pathlib import Path

    def fail(*args, **kw):
        raise AssertionError("unexpected filesystem access")

    a = dataset()
    b = dataset("Q")
    reissue = dataset(edition="v2", data=b"xyz")
    entries = [
        ("X", "gfc", None, a),
        ("X", "gfc", None, b),
        ("X", "gfc", None, reissue),
    ]
    monkeypatch.setattr(Path, "open", fail)
    kwargs = dict(model="X", edition="v1", representation="gfc", provider="P")
    for rows in (entries, reversed(entries)):
        result, member = _select_icgem(rows, **kwargs)
        assert result is a and member is None
    with pytest.raises(ValueError, match="Ambiguous"):
        _select_icgem(entries, model="X", edition="v1", representation="gfc")
    with pytest.raises(ValueError, match="edition"):
        _select_icgem(entries, **(kwargs | {"edition": "v0"}))
    with pytest.raises(ValueError, match="Missing"):
        _select_icgem(entries, **(kwargs | {"model": "x"}))
    assert _select_icgem(entries, **(kwargs | {"edition": "v2"}))[0] is reissue
    assert a.file.size == reissue.file.size and a.file.sha256 != reissue.file.sha256


def test_conflict_and_attribution():
    a = dataset()
    b = dataset(data=b"xyz")
    kw = dict(model="X", edition="v1", representation="zip", member="nested/x.gfc")
    rows = [("X", "zip", "nested/x.gfc", a), ("X", "zip", "another/x.gfc", b)]
    assert _select_icgem(rows, **kw) == (a, "nested/x.gfc")
    with pytest.raises(ValueError, match="member"):
        _select_icgem(rows, **(kw | {"member": None}))
    with pytest.raises(ValueError, match="Conflicting"):
        _select_icgem(rows + [("X", "zip", "nested/x.gfc", b)], **kw)
    with pytest.raises(ValueError, match="Missing exact"):
        _select_icgem(rows, **(kw | {"member": "x.gfc"}))
    with pytest.raises(ValueError, match="metadata"):
        _select_icgem([("X", "zip", "nested/x.gfc", replace(a, terms=""))], **kw)


@pytest.mark.parametrize(
    "kind, member",
    [("zip", None), ("zip", ""), ("zip", "dir/"), ("gfc", "x.gfc")],
)
def test_mismatched_representation(kind, member):
    entry = ("X", kind, member, dataset())
    with pytest.raises(ValueError, match="member"):
        _select_icgem(
            [entry], model="X", edition="v1", representation=kind, member=member
        )
