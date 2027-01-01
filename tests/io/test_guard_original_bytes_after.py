from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._record_index import (
    _edited_records,
    _plan_token_replacements,
    _record_index,
    _TokenEdit,
)


@pytest.mark.parametrize("archive", [False, True])
def test_edits_bound_to_snapshot(tmp_path, archive):
    raw = (
        b"opaque\xa0header\r\n\r\nend_of_head\r\n"
        b"gfc 0 0\t1.0  0.0 comment\r\nunknown ext\tgfc\nlast"
    )
    path = tmp_path / "model"
    member = "nested/model.gfc" if archive else None
    if archive:
        with ZipFile(path, "w") as z:
            z.writestr(member, raw)
            z.writestr("other", b"unused")
    else:
        path.write_bytes(raw)
    container = path.read_bytes()
    opts = dict(
        member=member,
        source_limit=1000,
        content_limit=1000,
        line_limit=100,
        index_limit=1000,
    )
    identity = dict(
        source_digest=sha256(container).hexdigest(),
        content_digest=sha256(raw).hexdigest(),
        member=member,
    )
    with _record_index(path, **opts) as index:
        s = raw.index(b"1.0")
        end = raw.index(b"0.0") + 3
        first = _TokenEdit(3, s, end, b"1.0  0.0", b"2.50  -0.0")
        t = raw.index(b"comment")
        second = _TokenEdit(3, t, t + 7, b"comment", b"x")
        p = _plan_token_replacements(index, [second, first], **identity)
        # Independent byte slices, no target serializer.
        expected = raw[:s] + b"2.50  -0.0" + raw[end:t] + b"x" + raw[t + 7 :]
        assert b"".join(_edited_records(index, p)) == expected
        assert path.read_bytes() == container
        assert p.edits == (first, second)
        for bad in (
            first._replace(start=s + 1, original=b".0  0.0"),
            first._replace(original=b"other"),
            first._replace(ordinal=4),
            first._replace(replacement=b"2.5  0\nnew"),
            first._replace(replacement=b"2.5\t0"),
            first._replace(replacement=b"2.5"),
        ):
            with pytest.raises(ValueError):
                _plan_token_replacements(index, [bad], **identity)
        with pytest.raises(ValueError):
            _plan_token_replacements(index, [first, first], **identity)
        with pytest.raises(ValueError):
            _plan_token_replacements(
                index, [first], **(identity | {"source_digest": "0" * 64})
            )
        for changed in ({"content_digest": "0" * 64}, {"member": "wrong"}):
            with pytest.raises(ValueError):
                _plan_token_replacements(index, [first], **(identity | changed))
        with pytest.raises(ValueError):
            next(
                _edited_records(
                    index, p._replace(edits=(first._replace(original=b"stale"),))
                )
            )
        final = _TokenEdit(5, len(raw) - 4, len(raw), b"last", b"final")
        assert (
            b"".join(
                _edited_records(
                    index, _plan_token_replacements(index, [final], **identity)
                )
            )
            == raw[:-4] + b"final"
        )
        assert b"".join(_edited_records(index, p._replace(edits=()))) == raw
        # Source path replacement does not change the open snapshot.
        path.rename(tmp_path / "old")
        path.write_bytes(b"new")
        assert b"".join(_edited_records(index, p)) == expected
    with _record_index(path, **(opts | {"member": None})) as fresh:
        with pytest.raises(ValueError):
            list(_edited_records(fresh, p))
