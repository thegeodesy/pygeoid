from pathlib import Path
from zipfile import ZipFile

import pytest

from pygeoid.io._model_output import _write_model_output


def test_archive_late_finalisation_preserves_destination(tmp_path, monkeypatch):
    target = tmp_path / "existing.zip"
    with ZipFile(target, "w") as archive:
        archive.writestr("a.gfc", b"old")
    before = target.read_bytes()
    original = ZipFile.close
    failed = []

    def fail_once(self):
        active = self.fp is not None and self.mode == "w"
        original(self)
        if active and not failed:
            failed.append(True)
            raise OSError("injected finalisation failure")

    monkeypatch.setattr(ZipFile, "close", fail_once)
    with pytest.raises(OSError, match="injected"):
        _write_model_output(
            target, lambda f: f.write(b"new"), member="a.gfc", replace=True
        )
    assert failed and target.read_bytes() == before
    assert tuple(tmp_path.iterdir()) == (target,)


def test_archive_nonoverwrite_publication_race(tmp_path):
    target = tmp_path / "race.zip"

    def race(f):
        f.write(b"staged")
        with ZipFile(target, "w") as archive:
            archive.writestr("rival.gfc", b"rival")

    with pytest.raises(FileExistsError):
        _write_model_output(target, race, member="a.gfc")
    with ZipFile(target) as archive:
        assert (
            archive.namelist() == ["rival.gfc"]
            and archive.read("rival.gfc") == b"rival"
        )
    assert list(Path(tmp_path).iterdir()) == [target]
