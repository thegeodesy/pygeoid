from hashlib import sha256
from zipfile import ZipFile

import pytest

from pygeoid.io._header_annotations import _header_annotations


def test_positional_inventory_preserves_exact_bytes(tmp_path):
    source = tmp_path / "source.zip"
    candidate = tmp_path / "candidate.gfc"
    original = (
        b" citation \xe9\r\n"
        b"modelname obsolete\n"
        b"begin_of_head old reset\n"
        b"radius 5\n"
        b"begin_of_head\tactive\r\n"
        b"modelname new  note\r\n"
        b"radius 2\tcomment\n"
        b"unknown same\n"
        b"unknown same\n"
        b"  \t\n"
        b"errors no  \n"
        b"end_of_head tail\n"
        b"gfc 0 0 1 0 body comment\n"
    )
    output = (
        b" citation \xe9\r\n"
        b"modelname obsolete\n"
        b"begin_of_head old reset\n"
        b"radius 5\n"
        b"begin_of_head\tactive\r\n"
        b"modelname new note\r\n"
        b"radius 7\tcomment\n"
        b"unknown same\n"
        b"norm fully_normalized\n"
        b" \t\n"
        b"errors no\n"
        b"end_of_head tail\r\n"
        b"gfc 0 0 1 0 altered body comment\n"
    )
    with ZipFile(source, "w") as archive:
        archive.writestr("elsewhere.gfc", b"end_of_head\n")
        archive.writestr("selected.gfc", original)
    candidate.write_bytes(output)
    container = source.read_bytes()

    result = _header_annotations(source, candidate, source_member="selected.gfc")
    assert result["source_identity"] == (
        sha256(container).hexdigest(),
        sha256(original).hexdigest(),
        "selected.gfc",
    )
    assert result["candidate_identity"] == (sha256(output).hexdigest(),) * 2 + (None,)
    assert result["source_annotations"] == (
        (0, "preamble", b"citation", b" citation \xe9\r\n"),
        (1, "preamble", b"modelname", b"modelname obsolete\n"),
        (2, "preamble", b"begin_of_head", b"begin_of_head old reset\n"),
        (3, "preamble", b"radius", b"radius 5\n"),
        (4, "reset", b"begin_of_head", b"\tactive\r\n"),
        (5, "header", b"modelname", b"  note\r\n"),
        (6, "header", b"radius", b"\tcomment\n"),
        (7, "uninterpreted", b"unknown", b"unknown same\n"),
        (8, "uninterpreted", b"unknown", b"unknown same\n"),
        (9, "uninterpreted", None, b"  \t\n"),
        (10, "header", b"errors", b"  \n"),
        (11, "end", b"end_of_head", b" tail\n"),
    )
    changes = result["changes"]
    assert [(c.ordinal, c.status) for c in changes] == [
        (5, "changed"),
        (8, "removed"),
        (9, "changed"),
        (10, "removed"),
        (11, "changed"),
    ]
    assert changes[0].source.raw == b"  note\r\n"
    assert changes[0].candidate.raw == b" note\r\n"
    assert changes[1].candidate is None
    assert changes[2].candidate.raw == b" \t\n"
    assert changes[3].source.raw == b"  \n"
    assert changes[4].candidate.raw == b" tail\r\n"
    assert source.read_bytes() == container and candidate.read_bytes() == output


def test_moving_text_and_repeated_recognised_keys_are_positional(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"radius 2 first\nradius 2 second\nend_of_head")
    b.write_bytes(b"radius 2 second\nradius 2 first\n# extra\nend_of_head")
    changes = _header_annotations(a, b)["changes"]
    assert [(c.ordinal, c.status) for c in changes] == [
        (0, "changed"),
        (1, "changed"),
        (2, "added"),
    ]
    assert changes[0].source.raw == b" first\n"
    assert changes[0].candidate.raw == b" second\n"
    assert changes[1].source.raw == b" second\n"
    assert changes[1].candidate.raw == b" first\n"
    assert changes[2].source is None
    assert changes[2].candidate.raw == b"# extra\n"
    # Even malformed repeated declarations are compared without collapsing
    # either comment; this helper does not validate scientific declarations.
    assert _header_annotations(a, a)["changes"] == ()


def test_blank_header_boundary_and_invalid_inputs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"\nend_of_head")
    b.write_bytes(b"end_of_head")
    assert _header_annotations(a, b)["changes"] == (
        (0, "removed", (0, "uninterpreted", None, b"\n"), None),
    )
    assert _header_annotations(b, b)["source_annotations"] == ()
    # A recognised keyword without its value is retained verbatim.
    a.write_bytes(b"radius\nend_of_head")
    assert _header_annotations(a, b)["source_annotations"] == (
        (0, "header", b"radius", b"radius\n"),
    )
    a.write_bytes(b"# no terminator\n")
    with pytest.raises(ValueError, match="Missing end_of_head"):
        _header_annotations(a, b)
    for kwargs in (
        {"size_limit": 1},
        {"line_limit": 1},
        {"index_limit": 8},
    ):
        with pytest.raises(ValueError, match="budget"):
            _header_annotations(b, b, **kwargs)


def test_canonical_export_reports_annotation_loss(tmp_path):
    from pygeoid.models import GlobalGravityModel

    a, b = tmp_path / "a.gfc", tmp_path / "b.gfc"
    original = (
        b"citation note\n"
        b"begin_of_head\n"
        b"modelname Audit \tcomment\n"
        b"product_type gravity_field\n"
        b"earth_gravity_constant 4\n"
        b"radius 2\n"
        b"max_degree 0\n"
        b"errors no\n"
        b"norm fully_normalized\n"
        b"tide_system zero_tide\n"
        b"unknown twice\n"
        b"unknown twice\n"
        b"end_of_head\n"
        b"gfc 0 0 1 0\n"
    )
    a.write_bytes(original)
    GlobalGravityModel.from_file(a).to_file(b)
    result = _header_annotations(a, b)
    assert result["candidate_annotations"] == ()
    assert [(c.ordinal, c.status, c.source.raw) for c in result["changes"]] == [
        (0, "removed", b"citation note\n"),
        (2, "removed", b" \tcomment\n"),
        (10, "removed", b"unknown twice\n"),
        (11, "removed", b"unknown twice\n"),
    ]
    assert a.read_bytes() == original
