"""Validate declared monthly filter history and exact operator identity."""

from collections.abc import Mapping, Set
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.numerics import Harmonics, harmonic_index

from ._filter_operator import _harmonic_operator
from ._gaussian_width import _gaussian_width
from ._low_degree import _valid_month
from ._model import GravityModel


def _filter_history(
    model,
    matrix,
    *,
    centre,
    release,
    degree,
    product,
    identity,
    expected_identity,
    ordering,
    operator_ordering,
    modes,
    complete,
    prior,
):
    """Do not infer a DDK solution from supplied matrix values."""
    if any(
        isinstance(v, (Mapping, Set, str, bytes)) or np.ma.is_masked(v)
        for v in (ordering, operator_ordering)
    ):
        raise ValueError("Expected ordered coefficient identities")
    ordering = tuple(ordering)
    if (
        type(degree) is not int
        or centre not in ("CSR", "GFZ", "JPL")
        or release != "RL06"
        or degree not in (60, 96)
        or product not in ("raw", *(f"DDK{i}" for i in range(1, 9)))
        or not identity
        or identity != expected_identity
        or ordering != tuple(operator_ordering)
    ):
        raise ValueError("Invalid product or operator identity")
    if product != "raw" or prior:
        raise ValueError("Already filtered")
    if model.degree > degree:
        raise ValueError("Model exceeds declared product bandwidth")
    return _harmonic_operator(
        model,
        matrix,
        ordering=ordering,
        source=identity,
        prior_filter=None,
        modes=modes,
        complete=complete,
    )


class _FilteredMonth(NamedTuple):
    label: str | tuple[int, int]
    model: GravityModel | None
    metadata: dict | None


def _filter_sequence(
    rows,
    matrix,
    *,
    centre,
    release,
    degree,
    identity,
    expected_identity,
    operator_ordering,
    complete,
):
    """Apply one supplied operator to an explicitly matched release sequence.

    Supply a text label or a (year, month) pair for each month.
    Each input is (label, model, metadata), with metadata containing
    centre, release, degree, product, prior, ordering and modes. A gap
    has both model and metadata None. Named prefiltered products are
    preserved only if their explicit history matches the operator
    identity; a raw product with prior filtering is rejected. New
    operator applications record the exact identity in prior, without
    inferring any named DDK product from the matrix. The limit of
    1024 active coefficients applies only to dense operator applications.
    Prefiltered fields can retain the full declared degree band.
    """
    if (
        centre not in ("CSR", "GFZ", "JPL")
        or release != "RL06"
        or type(degree) is not int
        or degree not in (60, 96)
        or not isinstance(identity, str)
        or not identity.strip()
        or identity != expected_identity
        or complete is not True
        or isinstance(operator_ordering, (Mapping, Set, str, bytes))
        or np.ma.is_masked(operator_ordering)
    ):
        raise ValueError("Invalid sequence release or operator declaration")
    keys = tuple(operator_ordering)
    checked = []
    seen = set()
    first = None
    for label, model, metadata in rows:
        if (
            not (_valid_month(label) or isinstance(label, str) and label.strip())
            or label in seen
        ):
            raise ValueError("Invalid or repeated month identity")
        seen.add(label)
        if model is None:
            if metadata is not None:
                raise ValueError("Gap must have no field metadata")
            checked.append(_FilteredMonth(label, None, None))
            continue
        if (
            not isinstance(model, GravityModel)
            or not isinstance(metadata, Mapping)
            or set(metadata)
            != {"centre", "release", "degree", "product", "prior", "ordering", "modes"}
            or (metadata["centre"], metadata["release"], metadata["degree"])
            != (centre, release, degree)
            or type(metadata["degree"]) is not int
            or model.degree > degree
        ):
            raise ValueError("Mixed or incompatible monthly release support")
        if (
            model.frame is None
            or model.tide_system is None
            or (
                model.source and any("omitted" in n.lower() for n in model.source.notes)
            )
        ):
            raise ValueError("Expected known complete model support")
        if first is None:
            first = model
        if any(
            getattr(model, attr) != getattr(first, attr)
            for attr in (
                "body",
                "frame",
                "tide_system",
                "gm",
                "radius",
                "degree",
                "first_degree",
            )
        ):
            raise ValueError(
                "Inconsistent monthly physical convention or degree support"
            )
        ordering = metadata["ordering"]
        if (
            isinstance(ordering, (Mapping, Set, str, bytes))
            or np.ma.is_masked(ordering)
            or tuple(ordering) != keys
        ):
            raise ValueError("Incompatible monthly coefficient ordering")
        if (metadata["product"] == "raw" and len(keys) > 1024) or len(keys) != (
            model.degree + 1
        ) ** 2 - model.first_degree**2:
            raise ValueError("Invalid small operator degree support")
        expected = {
            (k, n, m)
            for n in range(model.first_degree, model.degree + 1)
            for m in range(n + 1)
            for k in (("C",) if m == 0 else ("C", "S"))
        }
        if len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError("Incompatible harmonic ordering")
        modes = metadata["modes"]
        start = harmonic_index(model.first_degree, 0)
        if not isinstance(modes, Mapping) or any(
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(mode, Harmonics)
            or mode.degree != model.degree
            or mode.cosine[:start].any()
            or mode.sine[:start].any()
            for key, mode in modes.items()
        ):
            raise ValueError("Incompatible labelled mode support")
        product, prior = metadata["product"], metadata["prior"]
        if not isinstance(prior, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in prior
        ):
            raise ValueError("Expected explicit filter history tuple")
        if product == "raw":
            if prior:
                raise ValueError("Already filtered")
        elif product not in tuple(f"DDK{i}" for i in range(1, 9)) or prior != (
            identity,
        ):
            raise ValueError("Unmatched prefiltered product history")
        checked.append(
            _FilteredMonth(
                label, model, dict(metadata, ordering=keys, modes=dict(modes))
            )
        )
    result = []
    for label, model, metadata in checked:
        if model is None or metadata["product"] != "raw":
            result.append(_FilteredMonth(label, model, metadata))
            continue
        filtered, modes, applied = _filter_history(
            model,
            matrix,
            **metadata,
            identity=identity,
            expected_identity=expected_identity,
            operator_ordering=keys,
            complete=complete,
        )
        result.append(
            _FilteredMonth(
                label, filtered, dict(metadata, modes=modes, prior=(applied,))
            )
        )
    return tuple(result)


@dataclass(frozen=True, slots=True)
class SmoothingStage:
    """Immutable identity of a declared smoothing operation.

    Use the constructors to bind an explicit convention and physical
    radius where required. Angular sigma is in radians; metric radius
    in metres. Transfer factors are signed and dimensionless. The
    declaration is retained separately from the canonical signature.
    """

    identity: str
    convention: str
    kind: str
    sigma_rad: float | None
    radius_m: float | None
    degrees: tuple[int, ...]
    factors: tuple[float, ...]
    declaration: tuple

    def __post_init__(self):
        if any(
            not isinstance(x, str) or not x.strip()
            for x in (self.identity, self.convention)
        ):
            raise ValueError("Require nonempty stage identity and convention")
        if not isinstance(self.declaration, tuple):
            raise ValueError("Require immutable declaration")
        if self.kind == "gaussian":
            if (
                len(self.declaration) != 3
                or type(self.declaration[0]) not in (int, float)
                or not isfinite(self.declaration[0])
                or self.declaration[0] < 0
                or not all(
                    isinstance(x, str) and x.strip() for x in self.declaration[1:]
                )
                or type(self.sigma_rad) not in (int, float)
                or not isfinite(self.sigma_rad)
                or self.sigma_rad < 0
                or self.radius_m is not None
                and (
                    type(self.radius_m) not in (int, float)
                    or not isfinite(self.radius_m)
                    or self.radius_m <= 0
                )
                or self.degrees != ()
                or self.factors != ()
            ):
                raise ValueError("Invalid Gaussian signature")
        elif self.kind == "degree-transfer":
            if (
                self.declaration
                or self.sigma_rad is not None
                or self.radius_m is not None
                or not isinstance(self.degrees, tuple)
                or not isinstance(self.factors, tuple)
                or not self.degrees
                or len(self.degrees) != len(self.factors)
                or any(type(n) is not int or not 0 <= n <= 2190 for n in self.degrees)
                or self.degrees != tuple(range(self.degrees[0], self.degrees[-1] + 1))
                or not all(
                    type(w) in (int, float) and isfinite(w) for w in self.factors
                )
            ):
                raise ValueError("Invalid degree transfer signature")
        else:
            raise ValueError("Unknown smoothing kind")

    @classmethod
    def gaussian(cls, identity, *, width, definition, radius, convention):
        """Record one Gaussian stage with explicit width definition.

        Parameters
        ----------
        identity, convention : str
            Unique stage identifier and mathematical convention/version.
        width : pint.Quantity
            Angular or metric width. For 'variance', supply sigma squared
            in explicit squared angular or length units.
        definition : {'6sigma', 'halftransfer', 'halfresponse', 'variance'}
            Meaning of the supplied width.
        radius : pint.Quantity or None
            Metric conversion radius; None for angular widths.

        Returns
        -------
        SmoothingStage
            Canonical angular sigma with the supplied declaration.
        """
        if not isinstance(width, u.Quantity):
            raise TypeError("Explicit width units required")
        m = np.asarray(width.magnitude)
        if np.ma.is_masked(width.magnitude) or m.ndim or m.dtype.kind not in "fiu":
            raise ValueError("Require real scalar width")
        if not np.isfinite(m) or m < 0:
            raise ValueError("Require finite nonnegative width")
        # Compute the signature at the precision carried by the JSON record.
        original = (float(m), str(width.units), definition)
        width = original[0] * width.units
        if radius is not None:
            if (
                not isinstance(radius, u.Quantity)
                or np.ma.is_masked(radius.magnitude)
                or np.ndim(radius.magnitude)
                or np.asarray(radius.magnitude).dtype.kind not in "fiu"
            ):
                raise ValueError("Require real scalar radius with units")
            radius = float(radius.m_as(u.m)) * u.m
        if definition == "variance":
            if not width.check("[length] ** 2") and width.units not in (
                u.rad**2,
                u.deg**2,
                u.arcmin**2,
                u.arcsec**2,
            ):
                raise ValueError("Require explicit squared width units")
            width = 6 * width**0.5
            definition = "6sigma"
        sigma, _ = _gaussian_width(
            np.array([0]), width, definition=definition, radius=radius
        )
        r = None if radius is None else float(radius.m_as(u.m))
        return cls(
            identity,
            convention,
            "gaussian",
            float(sigma.m_as(u.rad)),
            r,
            (),
            (),
            original,
        )

    @classmethod
    def degree_transfer(cls, identity, *, degrees, factors, convention):
        """Record a contiguous explicit degree band and signed multipliers."""
        if any(hasattr(x, "units") or np.ma.is_masked(x) for x in (degrees, factors)):
            raise ValueError("Require unmasked numerical degrees and factors")
        n, f = np.asarray(degrees), np.asarray(factors)
        if (
            n.ndim != 1
            or n.dtype.kind not in "iu"
            or f.dtype.kind not in "fiu"
            or f.shape != n.shape
        ):
            raise ValueError("Invalid transfer arrays")
        return cls(
            identity,
            convention,
            "degree-transfer",
            None,
            None,
            tuple(map(int, n)),
            tuple(map(float, f)),
            (),
        )


@dataclass(frozen=True, slots=True)
class SmoothingHistory:
    """Record ordered smoothing stages without mutating an earlier history.

    An equivalent Gaussian has the same convention and angular sigma,
    within four binary64 epsilons. Distinct explicitly supplied metric
    radii are not conflated; an angular width has no declared radius.
    Degree transfers compare their exact degree labels and signed factors.
    Stage identifiers must always be unique. Reload records by constructing
    the stages and history anew; the same checks then apply.

    Examples
    --------
    >>> from pygeoid.models._filter_history import SmoothingHistory, SmoothingStage
    >>> stage = SmoothingStage.degree_transfer(
    ...     "first", degrees=[0, 1], factors=[1, 0.5], convention="v1")
    >>> SmoothingHistory().append(stage).stages[0].identity
    'first'
    """

    stages: tuple[SmoothingStage, ...] = ()

    def __post_init__(self):
        if not isinstance(self.stages, tuple):
            raise ValueError("Require immutable ordered stages")
        for i, stage in enumerate(self.stages):
            if not isinstance(stage, SmoothingStage):
                raise ValueError("Require smoothing stage records")
            for previous in self.stages[:i]:
                if stage.identity == previous.identity or _same_stage(stage, previous):
                    raise ValueError("Repeated smoothing stage")

    def records(self):
        """Return independent JSON-compatible stage declarations in order."""
        return tuple(asdict(stage) for stage in self.stages)

    @classmethod
    def from_records(cls, records):
        """Rebuild and verify persisted declarations and canonical signatures."""
        result = cls()
        for record in records:
            if not isinstance(record, Mapping) or set(record) != {
                "identity",
                "convention",
                "kind",
                "sigma_rad",
                "radius_m",
                "degrees",
                "factors",
                "declaration",
            }:
                raise ValueError("Invalid persisted smoothing declaration")
            original = dict(record)
            for k in ("degrees", "factors", "declaration"):
                if not isinstance(original[k], (list, tuple)):
                    raise ValueError("Expected ordered smoothing arrays")
                original[k] = tuple(original[k])
            # Validate types before comparison because True == 1.0 in Python.
            SmoothingStage(**original)
            if original["kind"] == "gaussian":
                value, units, definition = original["declaration"]
                radius = original["radius_m"]
                stage = SmoothingStage.gaussian(
                    original["identity"],
                    width=value * u.Unit(units),
                    definition=definition,
                    radius=None if radius is None else radius * u.m,
                    convention=original["convention"],
                )
            elif original["kind"] == "degree-transfer":
                stage = SmoothingStage.degree_transfer(
                    original["identity"],
                    degrees=original["degrees"],
                    factors=original["factors"],
                    convention=original["convention"],
                )
            else:
                raise ValueError("Unknown persisted smoothing kind")
            if asdict(stage) != original:
                raise ValueError("Persisted signature differs from declaration")
            result = result.append(stage)
        return result

    def append(self, stage):
        """Return a new checked history with the stage appended."""
        return SmoothingHistory((*self.stages, stage))


def _same_stage(left, right):
    if (left.kind, left.convention) != (right.kind, right.convention):
        return False
    if left.kind == "degree-transfer":
        return (left.degrees, left.factors) == (right.degrees, right.factors)
    tol = 4 * np.finfo(float).eps
    return (
        left.radius_m is None
        or right.radius_m is None
        or isclose(left.radius_m, right.radius_m, rel_tol=tol)
    ) and isclose(left.sigma_rad, right.sigma_rad, rel_tol=tol)
