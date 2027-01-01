"""Ordered, explicit filter applications on retained harmonic support."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from math import isclose
from typing import NamedTuple

import numpy as np
from thegeodesy import u

from ._band_filter import _band_filter, _DegreeCut
from ._degree_filter import _degree_filter
from ._gaussian_width import _gaussian_width
from ._model import GravityModel


@dataclass(frozen=True, slots=True)
class _TaperStep:
    identity: str
    specification: _DegreeCut
    truncate: bool


@dataclass(frozen=True, slots=True)
class _GaussianStep:
    identity: str
    length: u.Quantity
    definition: str
    radius: u.Quantity | None


class _FilterApplication(NamedTuple):
    identity: str
    signature: tuple
    parameters: tuple
    input_band: tuple[int, int]
    output_band: tuple[int, int]
    degrees: tuple[int, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _FilterSequenceResult:
    original: GravityModel
    model: GravityModel
    history: tuple[_FilterApplication, ...]


def _band(model):
    return model.first_degree, model.degree


def _check_model(model, complete):
    if (
        not isinstance(model, GravityModel)
        or complete is not True
        or model.degree > 2190
        or (
            model.source
            and any("omitted" in note.lower() for note in model.source.notes)
        )
    ):
        raise ValueError("Explicit complete supported model required")


def _repeated(signature, previous):
    """Allow for rounding of equivalent angular and metric declarations."""
    if signature[0] != "gaussian":
        return signature in previous
    return any(
        key[0] == "gaussian"
        and isclose(signature[1], key[1], rel_tol=4 * np.finfo(float).eps)
        for key in previous
    )


def _filter_sequence(field, steps, *, complete, unfiltered=None):
    """Apply a sequence of explicit tapers and Gaussian filters.

    Parameters
    ----------
    field : GravityModel or _FilterSequenceResult
        An original model declared unfiltered, or the result of an
        earlier sequence with its actual application history.
    steps : ordered iterable of _TaperStep or _GaussianStep
        Each step has a distinct application identity. A taper takes
        the existing versioned _DegreeCut specification and an explicit
        truncation flag. Gaussian smoothing takes its explicit length,
        mathematical definition and metric radius (None for angle).
        No parameter, operation or processing order is inferred.
    complete : bool
        True confirms complete support over the model's retained band.
    unfiltered : bool or None
        True must explicitly declare a bare GravityModel unfiltered.
        Use None when continuing an existing result; history cannot be
        reset by redeclaring a continued result unfiltered.

    Returns
    -------
    _FilterSequenceResult
        Original model, final filtered model and ordered application
        records. Each record retains identity, operation signature,
        supplied parameters (including units), actual input/output
        inclusive bands and realised per-degree weights. Both formal
        and calibrated marginal standard errors are propagated by
        their absolute degree transfer and selected to the same band.

    Notes
    -----
    Identity reuse and repetition of the same realised mathematical
    specification are refused, including across continued sequences
    and under a different identity. Gaussian specifications are
    compared by their angular sigma with a relative tolerance of
    four binary64 epsilons for rounding of unit conversions, the
    radius ratio and the width divisor. Taper signatures use
    version, cutoff and transition width, even if the truncation
    flag changes. Distinct parameters may realise equal weights on a
    particular band and are not conflated. All recorded numbers are
    detached from caller-owned arrays and quantities.

    Operations act on the current band. Hard or gentle tapering
    may retain explicit zero-weight coefficients, or truncate to
    the specified cutoff plus transition width. A later operation
    cannot assume degrees removed by earlier truncation. This
    distinguishes ordering and support, despite diagonal transfers
    commuting on equal fixed support. No covariance is inferred.
    A bare GravityModel cannot prove that it was unfiltered: retain
    and pass the result wrapper rather than extracting its model
    and discarding the recorded provenance.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics
    >>> model = GravityModel(name="synthetic", body="Earth",
    ...     gm=4*u.m**3/u.s**2, radius=2*u.m, tide_system="zero-tide", frame="F",
    ...     coefficients=Harmonics([1,2,3], [0,0,4]))
    >>> cut = _DegreeCut(0, 0, "icgem-barthelmes-eq6-v1")
    >>> step = _TaperStep("hard", cut, False)
    >>> result = _filter_sequence(model, [step], complete=True, unfiltered=True)
    >>> result.model.coefficients.cosine.tolist()
    [1.0, 0.0, 0.0]
    >>> result.history[0].output_band
    (0, 1)
    """
    if isinstance(steps, (str, bytes, Mapping, Set)):
        raise ValueError("Expected explicitly ordered filter steps")
    steps = tuple(steps)
    if isinstance(field, _FilterSequenceResult):
        if unfiltered is not None:
            raise ValueError("Cannot reset actual filter history")
        original, current, history = field.original, field.model, tuple(field.history)
    else:
        if unfiltered is not True:
            raise ValueError("Explicit unfiltered model declaration required")
        original = current = field
        history = ()
    _check_model(original, complete)
    _check_model(current, complete)

    identities, signatures = set(), set()
    prior_band = _band(original)
    for record in history:
        if (
            not isinstance(record, _FilterApplication)
            or record.input_band != prior_band
            or record.identity in identities
            or _repeated(record.signature, signatures)
        ):
            raise ValueError("Inconsistent actual filter history")
        identities.add(record.identity)
        signatures.add(record.signature)
        prior_band = record.output_band
    if prior_band != _band(current):
        raise ValueError("Current support differs from recorded history")

    records = list(history)
    for step in steps:
        if not isinstance(step, (_TaperStep, _GaussianStep)):
            raise ValueError("Unknown filter step")
        if (
            not isinstance(step.identity, str)
            or not step.identity.strip()
            or step.identity in identities
        ):
            raise ValueError("Invalid or duplicate filter identity")
        input_band = _band(current)
        if isinstance(step, _TaperStep):
            cut = step.specification
            if not isinstance(cut, _DegreeCut) or type(step.truncate) is not bool:
                raise ValueError("Require explicit versioned taper and truncation")
            signature = ("taper", cut.version, cut.cutoff, cut.transition_width)
            parameters = (*signature[1:], step.truncate)
            if _repeated(signature, signatures):
                raise ValueError("Duplicate filter specification in history")
            degrees, weights, filtered = _band_filter(
                current,
                cutoff=cut.cutoff,
                transition_width=cut.transition_width,
                complete=complete,
            )
            if step.truncate:
                filtered = filtered.select(max_degree=cut.cutoff + cut.transition_width)
        else:
            degrees = np.arange(current.first_degree, current.degree + 1)
            sigma, weights = _gaussian_width(
                degrees, step.length, definition=step.definition, radius=step.radius
            )
            signature = ("gaussian", float(sigma.m_as(u.rad)))
            parameters = (
                float(step.length.magnitude),
                str(step.length.units),
                step.definition,
                None
                if step.radius is None
                else (float(step.radius.magnitude), str(step.radius.units)),
                signature[1],
            )
            if _repeated(signature, signatures):
                raise ValueError("Duplicate filter specification in history")
            filtered = _degree_filter(current, degrees, weights, complete=complete)
        records.append(
            _FilterApplication(
                step.identity,
                signature,
                parameters,
                input_band,
                _band(filtered),
                tuple(map(int, degrees)),
                tuple(map(float, weights)),
            )
        )
        identities.add(step.identity)
        signatures.add(signature)
        current = filtered
    return _FilterSequenceResult(original, current, tuple(records))
