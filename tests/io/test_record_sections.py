from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._record_index import _record_index, _section_records


@pytest.mark.parametrize("archive", [False, True])
def test_sections(tmp_path, archive):
    raw = b"modelname old\r\nbegin_of_head\nmodelname new\t comment\nunknown 1\nend_of_head\r\ngfc 0 0 1D-9999 -0"
    p = tmp_path / "data"
    member = "x" if archive else None
    if archive:
        with ZipFile(p, "w") as z:
            z.writestr(member, raw)
    else:
        p.write_bytes(raw)
    with _record_index(
        p,
        member=member,
        source_limit=1000,
        content_limit=1000,
        line_limit=100,
        index_limit=100,
    ) as idx:
        assert idx.content_digest == sha256(raw).hexdigest()
        records = list(_section_records(idx))
        assert [x[1] for x in records] == [
            "preamble",
            "reset",
            "header",
            "uninterpreted",
            "end",
            "record",
        ]
        assert b"".join(x[3].raw for x in records) == raw
        assert list(_section_records(idx, keyword=b"gfc"))[0][0] == 5
        assert list(records[-1][3].tokens())[-2][0] == b"1D-9999"
    with pytest.raises(ValueError, match="closed"):
        list(_section_records(idx))
