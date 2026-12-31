"""Offline catalogue selection and inspection of synthetic originals."""

import socket
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io import (
    DatasetStatus,
    _catalogue,
    collections,
    datasets,
    inspect_datasets,
    verify_datasets,
)

NGS = (
    ("colorado.land", "ngs-2021"),
    ("colorado.ms05", "median-debiased-1hz"),
    ("colorado.refb", "v050317a"),
    ("colorado.gpsbm", "v2.2"),
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected retrieval or network access")

    monkeypatch.setitem(sys.modules, "pooch", None)
    monkeypatch.setattr(DatasetFile, "fetch", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected)


def test_provider_selection():
    provider = datasets("colorado")[0].provider
    selected = datasets(provider=provider)
    assert tuple((d.file.id, d.file.edition) for d in selected) == NGS
    assert selected == datasets("colorado", provider=provider) == datasets("colorado")
    assert datasets("auvergne", provider=provider) == ()
    assert datasets("japan", provider=provider) == ()

    regions = [c.id for c in collections() if c.id != "icgem"]
    assert len(regions) == 6
    (model,) = datasets("icgem")
    assert datasets(provider=model.provider) == (model,)
    assert all(not datasets(region, provider=model.provider) for region in regions)


def test_provider_uses_current_entries(monkeypatch):
    entries = datasets()
    changed = replace(entries[-1], provider="Synthetic provider")
    monkeypatch.setattr(_catalogue, "_DATASETS", (changed, *entries[:-1]))
    assert datasets(provider=changed.provider) == (changed,)
    with pytest.raises(KeyError, match="ICGEM"):
        datasets(provider=entries[-1].provider)


def test_invalid_filters():
    provider = datasets("colorado")[0].provider
    with pytest.raises(TypeError):
        datasets("colorado", provider)
    with pytest.raises(KeyError, match="collection") as caught:
        datasets("unlisted", provider=provider)
    assert caught.value.args == ("unlisted",)
    with pytest.raises(KeyError, match="unknown"):
        datasets("japan", provider="unknown")


@pytest.fixture
def originals(monkeypatch):
    """Pin distinct synthetic bytes without changing the public selection keys."""
    entries = []
    for entry in datasets():
        data = entry.file.id.encode()
        file = replace(entry.file, size=len(data), sha256=sha256(data).hexdigest())
        entries.append(replace(entry, file=file))
    monkeypatch.setattr(_catalogue, "_DATASETS", tuple(entries))
    return datasets("colorado")


def _write(root, entry):
    path = root / entry.file.filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(entry.file.id.encode())
    return path


def _snapshot(root):
    contents = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            contents[path] = path.readlink()
        else:
            contents[path] = path.read_bytes() if path.is_file() else None
    return contents


@pytest.mark.parametrize("relative_root", [".", "absent/.."])
def test_mixed_cache(tmp_path, originals, relative_root):
    root = tmp_path / "cache"
    _write(root, originals[0])
    damaged = _write(root, originals[1])
    damaged.write_bytes(b"colorado.ms06")
    assert damaged.stat().st_size == originals[1].file.size
    root /= relative_root
    before = _snapshot(tmp_path)

    results = inspect_datasets(iter(NGS), root=root)
    assert isinstance(results, tuple)
    assert [r.outcome for r in results] == [
        "verified",
        "mismatch",
        "missing",
        "missing",
    ]
    for result, entry in zip(results, originals, strict=True):
        assert isinstance(result, DatasetStatus)
        assert (result.id, result.edition) == (entry.file.id, entry.file.edition)
        assert result.citation == entry.citation
        assert result.reason
    assert "SHA-256" in results[1].reason
    assert originals[2].file.filename in results[2].reason
    with pytest.raises(ValueError, match="colorado.ms05"):
        verify_datasets(NGS, root=root)
    with pytest.raises(FileNotFoundError, match="colorado.refb"):
        verify_datasets(NGS[2:], root=root)
    assert _snapshot(tmp_path) == before


def test_absent_root_and_renamed_original(tmp_path, originals):
    root = tmp_path / "absent"
    renamed = _write(tmp_path, originals[0]).rename(tmp_path / "survey.dat")
    before = _snapshot(tmp_path)
    assert originals[0].verify_local(renamed) == renamed
    for cache in (root, tmp_path):
        results = inspect_datasets(reversed(NGS), root=cache)
        assert [(r.id, r.edition) for r in results] == list(reversed(NGS))
        assert all(r.outcome == "missing" for r in results)
    assert not root.exists()
    assert _snapshot(tmp_path) == before


def test_cache_root_is_a_file(tmp_path):
    root = tmp_path / "cache"
    root.write_bytes(b"existing file")
    before = _snapshot(tmp_path)
    (result,) = inspect_datasets(NGS[:1], root=root)
    assert result.outcome == "unsafe"
    assert "cache root" in result.reason
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 3, 1)])
@pytest.mark.parametrize(
    "relative_root", ["cache", "absent/../cache", "cache/..", "cache/../missing"]
)
def test_circular_cache_root(tmp_path, order, relative_root):
    root = tmp_path / "cache"
    try:
        root.symlink_to(root.name, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Cannot create symbolic links on this filesystem: {exc}")

    before = _snapshot(tmp_path)
    entries = datasets("colorado")
    cache = tmp_path / relative_root
    with pytest.raises(KeyError, match="other"):
        inspect_datasets([NGS[0], (NGS[1][0], "other")], root=cache)
    results = inspect_datasets((NGS[i] for i in order), root=cache)

    for result, i in zip(results, order, strict=True):
        assert (result.id, result.edition) == NGS[i]
        assert result.citation == entries[i].citation
        assert result.outcome == "unsafe"
        assert "cache root" in result.reason
        assert "link" in result.reason
    assert _snapshot(tmp_path) == before


def test_verifier_runtime_error_propagates(tmp_path, monkeypatch):
    def broken_verifier(self, root):
        raise RuntimeError("Unexpected verifier failure")

    monkeypatch.setattr(DatasetFile, "verify", broken_verifier)
    with pytest.raises(RuntimeError, match="Unexpected verifier failure"):
        inspect_datasets(NGS, root=tmp_path)


def test_inaccessible_and_disallowed_paths(tmp_path, originals, monkeypatch):
    denied = _write(tmp_path, originals[0])
    (tmp_path / originals[1].file.filename).mkdir(parents=True)
    _write(tmp_path, originals[2])
    _write(tmp_path, originals[3]).write_bytes(b"short")
    before = _snapshot(tmp_path)
    original_open = Path.open

    def restricted(path, *args, **kwargs):
        if path == denied:
            raise PermissionError("Access denied")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", restricted)
        results = inspect_datasets(NGS, root=tmp_path)

    assert [r.outcome for r in results] == [
        "unreadable",
        "unsafe",
        "verified",
        "mismatch",
    ]
    assert "Access denied" in results[0].reason
    assert "regular file" in results[1].reason
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("link", ["file", "directory", "dangling"])
@pytest.mark.parametrize("relative_root", [".", "absent/.."])
def test_managed_links(tmp_path, originals, link, relative_root):
    root = tmp_path / "cache"
    path = root / originals[0].file.filename
    supplied = _write(tmp_path / "supplied", originals[0])
    if link == "directory":
        path = path.parent
        supplied = supplied.parent
    elif link == "dangling":
        supplied = tmp_path / "missing"
    path.parent.mkdir(parents=True)
    try:
        path.symlink_to(supplied, target_is_directory=link == "directory")
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Cannot create symbolic links on this filesystem: {exc}")

    before = _snapshot(tmp_path)
    (result,) = inspect_datasets(NGS[:1], root=root / relative_root)
    assert result.outcome == "unsafe"
    assert "link" in result.reason
    assert _snapshot(tmp_path) == before


def test_validate_entire_selection_before_verifying(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("Inspected an invalid selection")

    monkeypatch.setattr(DatasetFile, "verify", unexpected)
    with pytest.raises(KeyError, match="other"):
        inspect_datasets([NGS[0], (NGS[1][0], "other")], root=tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        inspect_datasets([NGS[0], NGS[0]], root=tmp_path)
    with pytest.raises(ValueError):
        inspect_datasets([], root=tmp_path)
    with pytest.raises(TypeError):
        inspect_datasets(set(NGS), root=tmp_path)
