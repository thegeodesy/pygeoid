from pathlib import Path

import pytest

from pygeoid.io._model_destination import _resolve_destination


@pytest.mark.parametrize(
    "path,kw,expected",
    [
        ("a.GFC", {}, ("icgem", None)),
        (Path("a.b.gfc"), {}, ("icgem", None)),
        ("a", {"format": "ICGEM"}, ("icgem", None)),
        ("a.xyz", {"format": "icgem"}, ("icgem", None)),
        ("a.ZIP", {"member": "nested/x.GFC"}, ("icgem", "nested/x.GFC")),
        ("a.zip", {"member": "d/a.b", "format": "icgem"}, ("icgem", "d/a.b")),
    ],
)
def test_resolve(path, kw, expected):
    assert _resolve_destination(path, **kw) == expected


@pytest.mark.parametrize(
    "path,kw",
    [
        ("a", {}),
        ("a.gfc", {"format": "json"}),
        ("a.gz", {"format": "icgem"}),
        ("a.gfc", {"member": "x.gfc"}),
        ("a.zip", {}),
        ("a.zip", {"member": "../x.gfc"}),
        ("a.zip", {"member": "/x.gfc"}),
        ("a.zip", {"member": "dir/"}),
        ("a.zip", {"member": "C:/x.gfc"}),
        ("a.zip", {"member": "dir/C:/x.gfc"}),
        ("a.zip", {"member": "dir/.. /x.gfc"}),
        ("a.zip", {"member": "dir/x:extra.gfc"}),
        ("a.zip", {"member": "dir/nul.gfc"}),
        ("a.zip", {"member": "dir\\x.gfc"}),
        ("a.zip", {"member": "x.zip", "format": "icgem"}),
        ("a.zip", {"member": "x.bin"}),
        ("a.tar.gz", {"format": "icgem"}),
    ],
)
def test_rejections(path, kw):
    with pytest.raises(ValueError):
        _resolve_destination(path, **kw)


def test_existing_destination_unmodified(tmp_path):
    p = tmp_path / "existing.gfc"
    p.write_bytes(b"not a model")
    assert _resolve_destination(p) == ("icgem", None)
    assert p.read_bytes() == b"not a model"
    assert not (tmp_path / "new.zip").exists()
    assert _resolve_destination(tmp_path / "new.zip", member="x.gfc") == (
        "icgem",
        "x.gfc",
    )
    assert not (tmp_path / "new.zip").exists()
