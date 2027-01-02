"""Consent is exact, scoped and cannot authorise an unsupported representation."""

from datetime import datetime

import pytest

from pygeoid.io._export_decision import _export_decision, _ExportApproval
from pygeoid.io._output_profile import _OutputProduct

STATIC = _OutputProduct.STATIC_GRAVITY
TEMPORAL = _OutputProduct.TEMPORAL_GRAVITY
TIDE = _OutputProduct.OCEAN_TIDES
HEADER = (
    b"modelname Tiny\nproduct_type gravity_field\n"
    b"earth_gravity_constant 4\nradius 2\nmax_degree 0\n"
    b"errors formal\nnorm fully_normalized\nend_of_head\n"
)
OPTIONS = dict(inspection={"support": [(0, 0)]})


def _files(tmp_path, a, b):
    source, candidate, target = (
        tmp_path / name for name in ("source.gfc", "candidate.gfc", "publication.gfc")
    )
    source.write_bytes(a)
    candidate.write_bytes(b)
    return source, candidate, target


def test_join_loss_flags_and_exact_allow_list(tmp_path):
    # Distinct decimals decode to identical binary64 1; S zero is observed.
    old = HEADER + b"gfc 0 0 1.00000000000000000001 -0 2D-4 0 note\n"
    new = HEADER + b"gfc 0 0 1.0 -0.0 0.0002 0\n"
    args = (STATIC, *_files(tmp_path, old, new))
    decision = _export_decision(*args, **OPTIONS)
    expected = (
        "lexeme-changed",
        "lexical-framing",
        "lost-comments",
        "rounded-decimal",
        "source-identity",
    )
    assert decision.consentable == expected
    assert decision.unapproved == expected and not decision.allowed
    assert decision.blocking == ()
    partial = _ExportApproval(decision.scope, ("lost-comments",))
    assert _export_decision(*args, **OPTIONS, approval=partial).unapproved == tuple(
        flag for flag in expected if flag != "lost-comments"
    )
    accepted = _ExportApproval(decision.scope, expected)
    assert _export_decision(*args, **OPTIONS, approval=accepted).allowed
    for flags in (
        ("*",),
        ("lost-comments", "lost-comments"),
        ("decoded-value-changed",),
    ):
        with pytest.raises(ValueError, match="current consentable"):
            _export_decision(
                *args, **OPTIONS, approval=_ExportApproval(decision.scope, flags)
            )
    assert not args[-1].exists()
    assert args[1].read_bytes() == old and args[2].read_bytes() == new
    # Exact no-loss boundary: no approval is needed.
    args[2].write_bytes(old)
    # Existing canonical static reader permits trailing text; identical bytes
    # do not lose known record comments.
    same = _export_decision(*args, **OPTIONS)
    assert same.allowed and same.consentable == same.blocking == ()


def test_scope_rejects_target_product_member_and_candidate_changes(tmp_path):
    args = (
        STATIC,
        *_files(
            tmp_path, HEADER + b"gfc 0 0 1D0 0 0 0\n", HEADER + b"gfc 0 0 1.0 0 0 0\n"
        ),
    )
    dec = _export_decision(*args, **OPTIONS)
    approval = _ExportApproval(dec.scope, dec.consentable)
    for other in ((TEMPORAL, *args[1:]), (*args[:-1], tmp_path / "new.gfc")):
        with pytest.raises(ValueError, match="Stale"):
            _export_decision(*other, **OPTIONS, approval=approval)
    zip_args = (*args[:-1], tmp_path / "results.zip")
    z = _export_decision(*zip_args, member="a.gfc", **OPTIONS)
    with pytest.raises(ValueError, match="Stale"):
        _export_decision(
            *zip_args,
            member="b.gfc",
            **OPTIONS,
            approval=_ExportApproval(z.scope, z.consentable),
        )
    args[2].write_bytes(HEADER + b"gfc 0 0 1.00 0 0 0\n")
    with pytest.raises(ValueError, match="Stale"):
        _export_decision(*args, **OPTIONS, approval=approval)


def test_scientific_and_support_changes_are_not_waivable(tmp_path):
    old = HEADER + b"gfc 0 0 1 0 2e-4 9e-4\n"
    new = HEADER + b"gfc 0 0 2 0 2e-4 0\n"
    args = (STATIC, *_files(tmp_path, old, new))
    d = _export_decision(*args, **OPTIONS)
    assert set(d.blocking) == {"decoded-value-changed", "inactive-error-changed"}
    assert not _export_decision(
        *args, **OPTIONS, approval=_ExportApproval(d.scope, d.consentable)
    ).allowed
    with pytest.raises(ValueError, match="current consentable"):
        _export_decision(
            *args, **OPTIONS, approval=_ExportApproval(d.scope, d.blocking)
        )
    no_errors = HEADER.replace(b"errors formal", b"errors no")
    args[2].write_bytes(no_errors + b"gfc 0 0 1 0\n")
    assert "error-family-changed" in _export_decision(*args, **OPTIONS).blocking
    head = HEADER.replace(b"max_degree 0", b"max_degree 1")
    args[1].write_bytes(head + b"gfc 0 0 1 0 0 0\n")
    args[2].write_bytes(head + b"gfc 0 0 1 0 0 0\ngfc 1 0 0 0 0 0\ngfc 1 1 0 0 0 0\n")
    d = _export_decision(
        *args, inspection={"support": [(1, 0)], "source_zero_degrees": [1]}
    )
    assert set(d.blocking) >= {
        "omitted-support",
        "support-changed",
        "uninspected-support",
    }
    # A partial diagnostic must not approve an unobserved changed coefficient.
    args[1].write_bytes(head + b"gfc 0 0 1 0 0 0\ngfc 1 0 0 0 0 0\ngfc 1 1 1 0 0 0\n")
    d = _export_decision(*args, inspection={"support": [(0, 0)]})
    assert "uninspected-support" in d.blocking
    assert not _export_decision(
        *args,
        inspection={"support": [(0, 0)]},
        approval=_ExportApproval(d.scope, d.consentable),
    ).allowed


def test_temporal_and_tide_roundtrip_losses(tmp_path):
    h = HEADER.replace(b"end_of_head", b"format icgem2.0\nend_of_head")
    row = b"gfct 0 0 2 0 1e-4 0 20240101.0000 20240201.0000\n"
    args = (TEMPORAL, *_files(tmp_path, h + row.replace(b"2 0", b"2  0"), h + row))
    kw = dict(
        inspection=dict(
            epochs=[datetime(2024, 1, 1)],
            convention="gregorian-julian-year",
            endpoint="half-open",
        )
    )
    d = _export_decision(*args, **kw)
    assert d.consentable == ("lexical-framing", "source-identity")
    assert _export_decision(
        *args, **kw, approval=_ExportApproval(d.scope, d.consentable)
    ).allowed
    args[2].write_bytes(h + row.replace(b"2 0", b"3 0"))
    with pytest.raises(ValueError, match="amplitude"):
        _export_decision(*args, **kw)
    tide_h = (
        b"begin_of_head\nproduct_type ocean_tides\nmodelname T\n"
        b"earth_gravity_constant 4\nradius 2\nmax_degree 2\n"
        b"errors no\nend_of_head\n"
    )
    args = (
        TIDE,
        *_files(
            tmp_path,
            tide_h + b"oap 2 0 pro 001.234 1 359.9\n",
            tide_h + b"oap 2 0 pro 001.234 1 0\n",
        ),
    )
    kw = dict(
        inspection=dict(
            amplitude_unit="m", phase_unit="degree", phase_cycle="360", phase_atol="0.1"
        )
    )
    d = _export_decision(*args, **kw)
    assert d.consentable == (
        "lexeme-changed",
        "lexical-framing",
        "phase-residual",
        "source-identity",
    )
    assert not d.allowed
    assert _export_decision(
        *args, **kw, approval=_ExportApproval(d.scope, d.consentable)
    ).allowed
    kw["inspection"]["phase_atol"] = "0"
    with pytest.raises(ValueError, match="circular tide phase"):
        _export_decision(*args, **kw)
