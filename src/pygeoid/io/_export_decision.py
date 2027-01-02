"""Private consent decision for reviewed coefficient export candidates."""

from pathlib import Path
from typing import NamedTuple

from pygeoid.models import GlobalGravityModel

from ._coefficient_stream import _coefficient_stream
from ._icgem import _header, _lines
from ._output_profile import _output_profile, _OutputProduct
from ._polar_records import _combined_tide_records
from ._record_index import _record_index
from ._static_gfc import _classify_static_gfc
from ._static_roundtrip import _static_roundtrip
from ._temporal_roundtrip import _temporal_roundtrip
from ._temporal_source import _temporal_source
from ._tide_roundtrip import _tide_roundtrip


class _ExportScope(NamedTuple):
    product: _OutputProduct
    destination: Path
    format: str
    container: str
    member: str | None
    source: tuple[str, str, str | None]
    candidate: tuple[str, str, str | None]
    inspection: tuple


class _ExportApproval(NamedTuple):
    """Explicit allow-list for the exact decision scope shown to a caller."""

    scope: _ExportScope
    losses: tuple[str, ...]


class _ExportDecision(NamedTuple):
    scope: _ExportScope
    consentable: tuple[str, ...]
    blocking: tuple[str, ...]
    unapproved: tuple[str, ...]
    allowed: bool


def _static_flags(report):
    losses, blockers = set(), set()
    for row in report["rows"]:
        status = row["status"]
        if status in ("same", "both-absent"):
            continue
        if status in ("lexeme-changed", "rounded-decimal", "normalisation-converted"):
            losses.add(status)
        else:
            # Unknown future statuses also block.
            blockers.add(status)
    if report["lost_comments"]:
        losses.add("lost-comments")
        if any(section == "uninterpreted" for section, _, _ in report["lost_comments"]):
            blockers.add("opaque-source-records")
    if report["added_comments"]:
        blockers.add("added-uninterpreted-text")
    if report["source_normalisation"] != report["canonical_normalisation"]:
        losses.add("normalisation-declaration")
    if report["metadata_changes"]:
        blockers.add("scientific-metadata-changed")
    if report["source_error_families"] != report["canonical_error_families"]:
        blockers.add("error-family-changed")
    if report["source_omissions"] or report["canonical_omissions"]:
        blockers.add("omitted-support")
    return losses, blockers


def _degree(path, identity, normalisation, size_limit):
    # Read the existing header profile on a re-pinned snapshot. Never
    # approve a selected diagnostic subset as if it covered all records.
    with _coefficient_stream(
        path, member=identity[2], source_limit=size_limit, content_limit=size_limit
    ) as (stream, raw, content, selected):
        if (raw, content, selected) != identity:
            raise ValueError("Static snapshot changed during export inspection")
        return _header(_lines(stream), unnormalised=normalisation == "unnormalized")[
            "max_degree"
        ]


def _identity(index):
    return index.source_digest, index.content_digest, index.member


def _indexed_flags(profile, source, candidate, options):
    if profile.product is _OutputProduct.TEMPORAL_GRAVITY:
        report = _temporal_roundtrip(source, candidate, **options)
        _, _, _, opaque = _temporal_source(source)
        scope = (
            report.convention,
            report.endpoint,
            tuple(probe.epoch for probe in report.snapshots),
        )
        losses = set()
    else:
        # Intended tokens come from the selected verified original snapshot.
        original = _combined_tide_records(
            source,
            amplitude_unit=options["amplitude_unit"],
            phase_unit=options["phase_unit"],
        )
        rows = list(original.header["love_records"])
        rows.extend(
            (row["location"], row["raw"])
            for group in (original.cs, original.amplitude_phase)
            for row in group.values()
        )
        report = _tide_roundtrip(
            original.header["declared"].items(),
            [raw for _, raw in sorted(rows)],
            candidate,
            **options,
        )
        opaque = original.opaque
        scope = (
            options["amplitude_unit"],
            options["phase_unit"],
            options["phase_cycle"],
            options.get("phase_atol", "0"),
        )
        losses = set()
        if report.changed_lexemes:
            losses.add("lexeme-changed")
        if any(delta not in (None, 0) for delta in report.phase_residuals.values()):
            losses.add("phase-residual")
    # Unknown nonempty records cannot be assumed to be harmless comments.
    blockers = (
        {"opaque-source-records"}
        if any(record.raw.strip() for _, record in opaque)
        else set()
    )
    return scope, losses, blockers


def _export_decision(
    product,
    source,
    candidate,
    destination,
    *,
    inspection,
    approval=None,
    format=None,
    source_member=None,
    candidate_member=None,
    member=None,
    size_limit=16 << 20,
):
    """Decide whether reported export losses have explicit scoped consent.

    Parameters
    ----------
    product : _OutputProduct or scientific gravity model
        Explicit product, resolved using the existing writer-family policy.
    source, candidate : path-like
        Original and prepared candidate, inspected read-only.
    destination : path-like
        Intended publication name, which may differ from the staging name.
    inspection : dict
        Existing roundtrip keyword options for the selected product:
        static support and optional source_zero_degrees and
        canonical_zero_degrees; temporal epochs, convention and endpoint;
        tide amplitude_unit, phase_unit, phase_cycle and optional phase_atol.
    approval : _ExportApproval or None
        Exact scope from a prior decision and distinct consentable loss
        labels. No blanket consent; partial lists leave losses unapproved.
        New scopes or excess labels are refused.
    format, source_member, candidate_member, member : str or None
        Existing format and selected member declarations; member is the
        intended destination member, independent of staging.
    size_limit : int, optional
        Byte budget per enclosing and selected input, default 16 MiB.

    Returns
    -------
    _ExportDecision
        Exact identities and publication scope, consentable and unapproved
        loss labels, non-waivable blockers, and whether consent is complete.

    Notes
    -----
    Changed decoded values, exact zeros, error families, inactive errors,
    support or scientific conventions are not consentable lexical losses.
    Unknown static statuses and opaque temporal/tide records block.
    Existing roundtrip validation errors propagate and cannot be waived.
    A changed content digest records lexical/framing difference, and
    replacement of an enclosing identity is reported separately.
    The static inspection must cover every degree/order; a diagnostic
    subset blocks the decision. Temporal probes do not certify every time.
    This cannot bypass writer preflight.
    The caller must keep the candidate and destination pinned through
    publication; no file or approval is modified here.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> header = (b"modelname Tiny\\nproduct_type gravity_field\\n"
    ...           b"earth_gravity_constant 4\\nradius 2\\nmax_degree 0\\n"
    ...           b"errors no\\nnorm fully_normalized\\nend_of_head\\n")
    >>> with TemporaryDirectory() as folder:
    ...     a, b, target = (Path(folder)/name for name in
    ...                     ("original.gfc", "candidate.gfc", "target.gfc"))
    ...     _ = a.write_bytes(header + b"gfc 0 0 1D0 0\\n")
    ...     _ = b.write_bytes(header + b"gfc 0 0 1.0 0\\n")
    ...     args = (_OutputProduct.STATIC_GRAVITY, a, b, target)
    ...     opts = dict(inspection={"support": [(0, 0)]})
    ...     report = _export_decision(*args, **opts)
    ...     report.allowed
    ...     accepted = _ExportApproval(report.scope, report.consentable)
    ...     _export_decision(*args, **opts, approval=accepted).allowed
    False
    True
    """
    profile = _output_profile(product, destination, format=format, member=member)
    target = Path(destination).absolute()
    if approval is not None and (
        not isinstance(approval, _ExportApproval)
        or not isinstance(approval.scope, _ExportScope)
        or approval.scope[:5]
        != (profile.product, target, profile.format, profile.container, profile.member)
    ):
        raise ValueError("Stale approval for a different export scope")
    if not isinstance(inspection, dict):
        raise TypeError("Expected explicit roundtrip inspection options")
    options = inspection.copy()
    if type(size_limit) is not int or size_limit <= 0:
        raise ValueError("Expected positive input byte budget")
    if profile.product is _OutputProduct.STATIC_GRAVITY:
        if set(options) - {
            "support",
            "source_zero_degrees",
            "canonical_zero_degrees",
        } or ("support" not in options):
            raise ValueError("Expected static roundtrip inspection options")
        report = _static_roundtrip(
            source,
            candidate,
            source_member=source_member,
            canonical_member=candidate_member,
            size_limit=size_limit,
            **options,
        )
        a, b = report["source_identity"], report["canonical_identity"]
        checked = (
            report["support"],
            report["source_omissions"],
            report["canonical_omissions"],
        )
        losses, blockers = _static_flags(report)
        degree = max(
            _degree(source, a, report["source_normalisation"], size_limit),
            _degree(candidate, b, report["canonical_normalisation"], size_limit),
        )
        if len(report["support"]) != (degree + 1) * (degree + 2) // 2:
            blockers.add("uninspected-support")
        if isinstance(product, GlobalGravityModel):
            classification = _classify_static_gfc(product)
            checked += (classification, product.name, product.source)
            blockers.update(k for k, _ in classification.blocking)
            if classification.replaced_identity:
                losses.add("source-identity")
            if classification.canonicalised_notes:
                losses.add("canonicalised-source-notes")
            if classification.caller_frame is not None:
                blockers.add("unrepresentable-frame")
    else:
        required = (
            {"epochs", "convention", "endpoint"}
            if profile.product is _OutputProduct.TEMPORAL_GRAVITY
            else {"amplitude_unit", "phase_unit", "phase_cycle"}
        )
        optional = (
            set()
            if profile.product is _OutputProduct.TEMPORAL_GRAVITY
            else {"phase_atol"}
        )
        if not required <= options.keys() or options.keys() - required - optional:
            raise ValueError("Expected matching roundtrip inspection options")
        limits = dict(
            source_limit=size_limit,
            content_limit=size_limit,
            line_limit=65536,
            index_limit=32 << 20,
        )
        with (
            _record_index(source, member=source_member, **limits) as original,
            _record_index(candidate, member=candidate_member, **limits) as proposed,
        ):
            a, b = _identity(original), _identity(proposed)
            checked, losses, blockers = _indexed_flags(
                profile, original, proposed, options
            )
    if a != b:
        losses.add("source-identity")
    if a[1] != b[1]:
        losses.add("lexical-framing")
    scope = _ExportScope(
        profile.product,
        target,
        profile.format,
        profile.container,
        profile.member,
        a,
        b,
        checked,
    )
    if approval is None:
        accepted = ()
    else:
        if not isinstance(approval, _ExportApproval) or approval.scope != scope:
            raise ValueError("Stale approval for a different export scope")
        accepted = approval.losses
        if (
            not isinstance(accepted, tuple)
            or not all(isinstance(label, str) for label in accepted)
            or len(set(accepted)) != len(accepted)
            or set(accepted) - losses
        ):
            raise ValueError("Approval must list only current consentable losses")
    missing = tuple(sorted(losses - set(accepted)))
    return _ExportDecision(
        scope,
        tuple(sorted(losses)),
        tuple(sorted(blockers)),
        missing,
        not blockers and not missing,
    )
