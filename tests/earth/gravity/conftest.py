"""Local ICGEM test data."""

import tarfile
from pathlib import Path

import pytest

from pygeoid.io import read_icgem


@pytest.fixture(scope="module")
def egm96(tmp_path_factory):
    archive = Path(__file__).parent / "data/egm96.gfc.tar.gz"
    path = tmp_path_factory.mktemp("harmonics") / "egm96.gfc"
    with tarfile.open(archive) as data:
        path.write_bytes(data.extractfile("egm96.gfc").read())
    return read_icgem(path, zero_degrees=(1,))
