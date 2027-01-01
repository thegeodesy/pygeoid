from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from zipfile import ZipFile

import pytest
from thegeodesy.data import DatasetFile

from pygeoid.io._catalogue import Dataset
from pygeoid.io._monthly_coverage import _MonthlyRecord
from pygeoid.io._monthly_replay import _monthly_replay


def test_replay(tmp_path):
    p = tmp_path / "x"
    raw = (
        b"modelname X\nproduct_type gravity_field\nearth_gravity_constant 4e14\n"
        b"radius 6e6\nmax_degree 0\nerrors no\nend_of_head\ngfc 0 0 1 0\n"
    )
    p.write_bytes(raw)
    sha = sha256(raw).hexdigest()
    r = _MonthlyRecord(
        "C",
        "R",
        (2024, 12),
        "v1",
        datetime(2024, 12, 1),
        datetime(2025, 1, 1),
        datetime(2024, 12, 15),
        "x",
        sha,
    )
    ds = Dataset(
        "test",
        DatasetFile("x", "v1", "x", len(raw), sha, "https://example.invalid/x"),
        "gravity",
        "description",
        "provider",
        "citation",
        "terms",
        "digest",
        "2026-12-31",
    )
    kw = dict(
        frame="F",
        zero_degrees=(),
        source_limit=1000,
        content_limit=1000,
        centre="C",
        release="R",
        first=(2024, 12),
        last=(2025, 1),
        pins={},
    )
    out = _monthly_replay([r], {r: (ds, p, None)}, **kw)
    assert out[0][1][2].coefficients.cosine[0] == 1 and out[1][1] is None
    p.write_bytes(raw.replace(b"0 0 1 0", b"0 0 2 0"))
    with pytest.raises(ValueError):
        _monthly_replay([r], {r: (ds, p, None)}, **kw)

    p.write_bytes(raw)
    other = replace(ds, file=replace(ds.file, filename="other"))
    with pytest.raises(ValueError):
        _monthly_replay([r], {r: (other, p, None)}, **kw)

    archive = tmp_path / "a.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("current", raw)
        z.writestr("other", raw.replace(b"0 0 1 0", b"0 0 2 0"))
    digest = sha256(archive.read_bytes()).hexdigest()
    r2 = replace(r, filename="a.zip", edition="v2", sha256=digest)
    ds2 = replace(
        ds,
        file=replace(
            ds.file,
            filename="a.zip",
            edition="v2",
            sha256=digest,
            size=archive.stat().st_size,
        ),
    )
    files = {r: (ds, p, None), r2: (ds2, archive, "current")}
    for records in ([r, r2], [r2, r]):
        out = _monthly_replay(records, files, **(kw | {"pins": {r.month: "v2"}}))
        selected, _, m = out[0][1]
        assert selected == r2 and m.coefficients.cosine[0] == 1
        assert m.source.member == "current" and m.source.sha256 == digest
        assert sha in m.source.notes[-1]
