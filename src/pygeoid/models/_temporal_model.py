"""Resolve labelled temporal coefficient windows to a static model."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
from datetime import datetime
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.numerics import harmonic_index, harmonic_size

from ._epoch_coefficients import _epoch_model, _instant_year
from ._model import GravityModel, ModelSource, _constant, _label
from ._temporal_factors import _civil_elapsed, _civil_instants, _years


class _ResolvedEpoch(NamedTuple):
    model: GravityModel
    epoch: datetime | float
    convention: str
    static_support: tuple[int, ...]
    variable_support: tuple[int, ...]
    responses: tuple


def _ordered(values):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError("Expected ordered coefficient declarations")
    return tuple(values)


def _instant(value, civil):
    if civil:
        _civil_instants(value)
        return value
    return _instant_year(value)


def _amplitude(pair, zonal):
    values = _years(pair)
    if (
        values.shape != (2,)
        or not np.isfinite(values).all()
        or (zonal and values[1] != 0)
    ):
        raise ValueError("Expected finite C/S pair with zero zonal sine")
    return tuple(map(float, values))


def _windows(rows, *, civil, zonal):
    """Freeze all terms, including those outside the first requested epoch."""
    result = []
    spans = []
    for start, end, (base_id, base), terms in _ordered(rows):
        _label(base_id)
        static = start is None and end is None
        if not static:
            start, end = _instant(start, civil), _instant(end, civil)
            if start >= end:
                raise ValueError("Invalid coefficient window")
            spans.append((start, end))
        labels = {base_id}
        values = []
        for label, (kind, amp, origin, period) in _ordered(terms):
            _label(label)
            if static or label in labels:
                raise ValueError("Static coefficient or repeated temporal term")
            labels.add(label)
            origin = _instant(origin, civil)
            if kind in ("sine", "cosine"):
                period = _instant_year(period)
                if period <= 0:
                    raise ValueError("Expected positive period")
            elif kind not in ("linear", "constant") or period is not None:
                raise ValueError("Invalid temporal term or unexpected period")
            values.append((label, (kind, _amplitude(amp, zonal), origin, period)))
        result.append((start, end, (base_id, _amplitude(base, zonal)), tuple(values)))
    if not result:
        raise ValueError("Missing coefficient window")
    spans.sort()
    if (len(result) > 1 and len(spans) != len(result)) or any(
        a[1] > b[0] for a, b in zip(spans, spans[1:])
    ):
        raise ValueError("Overlapping coefficient windows")
    return tuple(result)


@dataclass(frozen=True, slots=True, kw_only=True)
class TemporalGravityModel:
    r"""Represent a global field with explicit coefficient validity windows.

    Parameters
    ----------
    degree : int
        Maximum degree from 0 to 2190, inclusive.
    entries : ordered iterable
        One sequence of windows per packed coefficient, ordered by
        increasing degree and then order, starting at degree zero. Each
        window is ``(start, end, (base_id, (C, S)), terms)``. Two None
        endpoints denote a static coefficient with no terms. Otherwise
        validity includes the start and excludes the end. Each term is
        ``(id, (kind, (C, S), origin, period))`` with a unique string label
        within this window. Supply fully normalised, phase-free real
        coefficients and zero sine amplitude at order zero. Amplitudes
        are dimensionless except linear rates per declared year. Periods
        are positive years for sine and cosine terms, otherwise None.
    convention : str
        Label for caller-resolved numerical years, or
        ``'gregorian-julian-year'`` for naive Gregorian datetimes
        with 365.25 civil days per year. Apply one convention to all
        endpoints, term origins and requested epochs.
    name, body : str
        Model edition and central body.
    frame : str or None
        Body-fixed frame realisation, or None when unknown.
    gm, radius : pint.Quantity
        Positive scalar gravitational parameter in m³/s² and expansion
        radius in m, or equivalent units.
    tide_system : str or None
        Permanent tide convention, or None when unknown.
    source : ModelSource
        Original source identity and decoding assumptions.

    Notes
    -----
    For each channel, add the base and the term amplitudes multiplied
    by their signed factors. For each term's elapsed time :math:`t`
    since its own origin and period :math:`P`, these are 1 for
    ``constant``, :math:`t` for ``linear``, :math:`\sin(2\pi t/P)` for
    ``sine`` and :math:`\cos(2\pi t/P)` for ``cosine``. The cosine
    amplitude therefore contributes in full at its origin. No physical
    time scale conversion or statistical independence is assumed.

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.models import ModelSource, TemporalGravityModel
    >>> cycle = ("annual", ("cosine", (0.25, 0), 2000, 1))
    >>> window = (2000, 2001, ("base", (1, 0)), (cycle,))
    >>> model = TemporalGravityModel(
    ...     degree=0, entries=[(window,)], convention="model-years",
    ...     name="Synthetic", body="Earth", frame=None, tide_system=None,
    ...     gm=4e14*u.m**3/u.s**2, radius=6e6*u.m,
    ...     source=ModelSource("synthetic", "0" * 64))
    >>> model.at_epoch(2000, convention="model-years").coefficients.cosine.tolist()
    [1.25]
    >>> result = model.at_epoch_with_responses(2000.5, convention="model-years")
    >>> float(dict(result.responses[0])["annual"])
    -1.0
    """

    degree: int
    entries: tuple
    convention: str
    name: str
    body: str
    frame: str | None
    gm: u.Quantity
    radius: u.Quantity
    tide_system: str | None
    source: ModelSource

    def __post_init__(self):
        if type(self.degree) is not int or not 0 <= self.degree <= 2190:
            raise ValueError("Invalid maximum degree")
        for label in (self.convention, self.name, self.body):
            _label(label)
        if self.frame is not None:
            _label(self.frame)
        if self.tide_system is not None:
            object.__setattr__(self, "tide_system", tide_system(self.tide_system))
        if not isinstance(self.source, ModelSource):
            raise TypeError("Expected explicit model source")
        object.__setattr__(self, "gm", _constant(self.gm, u.m**3 / u.s**2))
        object.__setattr__(self, "radius", _constant(self.radius, u.m))
        entries = _ordered(self.entries)
        if len(entries) != harmonic_size(self.degree):
            raise ValueError("Incomplete packed support")
        zonal = {harmonic_index(n, 0) for n in range(self.degree + 1)}
        civil = self.convention == "gregorian-julian-year"
        frozen = tuple(
            _windows(windows, civil=civil, zonal=i in zonal)
            for i, windows in enumerate(entries)
        )
        object.__setattr__(self, "entries", frozen)

    def to_file(
        self,
        path,
        *,
        epochs,
        version="icgem2.0",
        errors=None,
        records=None,
        format=None,
        member=None,
        overwrite=False,
    ):
        """Write a single canonical ICGEM 2.0 temporal coefficient file.

        Parameters
        ----------
        path : path-like
            Local output path. The default infers ICGEM from ``.gfc``.
            Set ``format="icgem"`` for another plain filename.
        epochs : iterable of datetime.datetime
            Nonempty explicit civil epoch probes with complete coverage.
        version : {'icgem2.0'}, optional
            Legacy 1.0 cannot represent bounded validity windows.
        errors : str or None, optional
            ICGEM error layout. Default uses the retained declaration.
        records : iterable of sequences of str or None, optional
            Exact retained parameter record lexemes in source order,
            including error columns, dates and periods. By default, use
            the records retained in the indexed reader's source notes.
            For a newly constructed model supply records and errors
            explicitly. No absent parameters or sigmas are fabricated.
        format : {'icgem'} or None, optional
            Coefficient format hint.
        member : None, optional
            Archive output is not supported.
        overwrite : bool, optional
            Replace an existing destination only after successful checks.

        Raises
        ------
        FileExistsError
            The path exists and replacement was not requested.
        ValueError
            The declared file format, model, parameters or epochs are
            incompatible with the requested export.

        Notes
        -----
        Require Earth, fully normalised phase-free amplitudes, the civil
        Gregorian-Julian year convention, and no unencoded frame. Preserve
        all retained parameter fields and verify them against the model,
        including windows outside the supplied probes. Reopen the staged
        file and compare the explicit epoch probes before publication.
        Source identity and whitespace are replaced; unknown metadata and
        unrepresentable windows, term origins or kinds are refused. An
        epoch-resolved static model is not a source of temporal records.

        Examples
        --------
        >>> from datetime import datetime
        >>> from pathlib import Path
        >>> from thegeodesy import u
        >>> from tempfile import TemporaryDirectory
        >>> from pygeoid.models import ModelSource, TemporalGravityModel
        >>> lo, hi = datetime(2024, 1, 1), datetime(2024, 2, 1)
        >>> model = TemporalGravityModel(
        ...     degree=0, entries=[((lo, hi, ("base", (2, 0)), ()),)],
        ...     convention="gregorian-julian-year", name="Synthetic", body="Earth",
        ...     frame=None, tide_system=None, gm=4*u.m**3/u.s**2, radius=2*u.m,
        ...     source=ModelSource("synthetic", "0"*64))
        >>> row = "gfct 0 0 2 0 20240101.0000 20240201.0000".split()
        >>> with TemporaryDirectory() as folder:
        ...     path = Path(folder) / "model.gfc"
        ...     model.to_file(path, epochs=[lo], errors="no", records=[row])
        ...     last = path.read_text().splitlines()[-1]
        >>> last
        'gfct 0 0 2 0 20240101.0000 20240201.0000'
        """
        from pygeoid._model_files import _to_temporal_file

        return _to_temporal_file(
            self,
            path,
            epochs=epochs,
            version=version,
            errors=errors,
            records=records,
            format=format,
            member=member,
            overwrite=overwrite,
        )

    def _civil_windows(self, epoch):
        # Select in exact civil time. Shift the selected window and each
        # origin relative to the target epoch before binary64 arithmetic.
        def offset(instant):
            return float(_civil_elapsed(instant, epoch, convention=self.convention))

        for windows in self.entries:
            for lo, hi, base, terms in windows:
                if lo is None:
                    yield windows
                    break
                if lo <= epoch < hi:
                    converted = tuple(
                        (label, (kind, amp, offset(origin), period))
                        for label, (kind, amp, origin, period) in terms
                    )
                    yield ((offset(lo), offset(hi), base, converted),)
                    break
            else:
                raise ValueError("Missing coefficient window")

    def at_epoch_with_responses(self, epoch, *, convention):
        """Resolve a field and signed parameter factors at one epoch.

        Parameters
        ----------
        epoch : float or datetime.datetime
            Scalar numerical year or naive Gregorian instant.
        convention : str
            Must match the model's declared year convention.

        Returns
        -------
        NamedTuple
            The static model, epoch, convention, packed indices of static
            and changing coefficients and one response row per packed
            coefficient. Each row lists the base and selected term
            identities with their signed amplitude factors. Trend factors
            have units of years and other factors are dimensionless.
            Apply the factors to C and S separately.

        Raises
        ------
        ValueError
            If the epoch or convention is incompatible, a coefficient
            lacks coverage or the result is unrepresentable.
        """
        if convention != self.convention:
            raise ValueError("Incompatible year convention")
        civil = convention == "gregorian-julian-year"
        epoch = _instant(epoch, civil)
        entries = self._civil_windows(epoch) if civil else self.entries
        result = _epoch_model(
            self.degree,
            entries,
            year=0.0 if civil else epoch,
            convention=convention,
            name=self.name,
            body=self.body,
            frame=self.frame,
            gm=self.gm,
            radius=self.radius,
            tide_system=self.tide_system,
            source=self.source,
        )
        model = result.model
        if civil:
            model = replace(
                model,
                source=replace(
                    self.source,
                    notes=(
                        *self.source.notes,
                        f"Resolved civil epoch {epoch.isoformat()} ({convention})",
                        "Epoch coefficient uncertainties not propagated",
                    ),
                ),
            )
        return _ResolvedEpoch(
            model,
            epoch,
            convention,
            result.static_support,
            result.variable_support,
            result.responses,
        )

    def at_epoch(self, epoch, *, convention):
        """Return the static field at an explicit epoch without extrapolation.

        Parameters
        ----------
        epoch : float or datetime.datetime
            Scalar numerical year or naive Gregorian instant.
        convention : str
            Must match the model's declared year convention.

        Returns
        -------
        GlobalGravityModel
            Nominal coefficients in the original reference system with
            the resolved epoch in the source notes. Uncertainties are
            absent. Use :meth:`at_epoch_with_responses` for signed factors.

        Raises
        ------
        ValueError
            If the epoch or convention is incompatible, a coefficient
            lacks coverage or the result is unrepresentable.
        """
        return self.at_epoch_with_responses(epoch, convention=convention).model

    def mean_with_responses(self, start, end, *, convention):
        """Resolve a static field and signed factors over a half-open interval.

        Parameters
        ----------
        start, end : float or datetime.datetime
            Endpoints on the same numerical year or naive Gregorian
            convention as the model. Require complete coverage of [start,
            end) by every packed coefficient, with positive duration.
        convention : str
            Must match the declared year convention.

        Returns
        -------
        NamedTuple
            Static mean model, interval, convention, static and variable
            packed support, signed response rows, term metadata and union
            of clipped interval boundaries. Rows contain (identity, factor)
            pairs in source order; repeated labels are not merged. Terms
            retain original and clipped windows, origins and periods;
            inactive terms have zero factors and no clipped window.
            Apply the factors to C and S separately. Linear rate factors
            are in years; all other factors are dimensionless. The
            nominal coefficients have no inferred uncertainties.

        Notes
        -----
        Record all validity joins and integrate each continuous term
        over its own clipped window. Weight the midpoint linear factor
        or periodic midpoint factor times sinc(duration / period) by
        the fraction of total interval duration. The model uses the
        original reference and retains source provenance. No extrapolation,
        interpolation across gaps or physical time-scale conversion.

        Raises
        ------
        ValueError
            For incompatible conventions, incomplete coverage, invalid
            interval or unrepresentable numerical factors.
        """
        from ._interval_model import _mean_model

        if convention != self.convention:
            raise ValueError("Incompatible year convention")
        civil = convention == "gregorian-julian-year"
        start, end = _instant(start, civil), _instant(end, civil)
        try:
            return _mean_model(self, start, end)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Unrepresentable interval mean") from exc

    def mean(self, start, end, *, convention):
        """Return a duration-weighted static field on an explicit interval.

        Parameters
        ----------
        start, end : float or datetime.datetime
            Half-open interval with complete coverage, as in
            mean_with_responses.
        convention : str
            Model's declared year convention.

        Returns
        -------
        GlobalGravityModel
            Nominal mean coefficients with source and interval provenance;
            uncertainty is absent. Use mean_with_responses for signed
            parameter factors.

        Examples
        --------
        >>> from pygeoid.models import ModelSource, TemporalGravityModel
        >>> cycle = ("cos", ("cosine", (2, 0), 2000, 1))
        >>> window = (2000, 2001, ("base", (1, 0)), (cycle,))
        >>> m = TemporalGravityModel(
        ...     degree=0, entries=[(window,)], convention="years",
        ...     name="M", body="Earth", frame=None, tide_system=None,
        ...     gm=4e14*u.m**3/u.s**2, radius=6e6*u.m,
        ...     source=ModelSource("synthetic", "0" * 64))
        >>> m.mean(2000, 2001, convention="years").coefficients.cosine.tolist()
        [1.0]
        """
        return self.mean_with_responses(start, end, convention=convention).model
