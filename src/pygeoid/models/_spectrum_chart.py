"""Dated, explicitly specified chart data, not physical field reductions."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
from thegeodesy import u

from ._chart_series import _chart_selection, _chart_series
from ._degree_amplitude import _physical_amplitude
from ._degree_power import _degree_power
from ._difference_spectrum import _readonly
from ._model import GravityModel, ModelSource, _constant, _label
from ._paired_power import _paired_power


@dataclass(frozen=True, slots=True)
class SpectrumChart:
    """Unrounded chart curves with explicit, dated display conventions.

    Use :meth:`from_model` or :meth:`from_pair` with declared conventions.
    All arrays retain the full ascending degree band; selection and
    individual/difference visibility are separate masks, not coefficient
    edits. None denotes an unresolved or inapplicable result. Coefficient
    power is dimensionless; physical chart values are in metres (geoid)
    or metres per squared second (gravity).

    Notes
    -----
    A geoid chart uses the spherical approximation A_V/gamma, not a
    geoid-height calculation. Gravity can mean radial acceleration RMS
    or the spherical anomaly RMS, with factors (n+1)/r and |n-1|/r,
    respectively. A difference curve is the norm of the coefficient
    difference, not the difference of the two individual norms.
    No particular service convention, reference or rounding is inferred.
    """

    as_of: date
    functional: str
    reference: str | None
    normal_zonals: tuple | None
    evaluation_radius: u.Quantity | None
    normal_gravity: u.Quantity | None
    signal_basis: str | None
    variance_mode: str | None
    gravity_mode: str | None
    cumulative_mode: str | None
    decimal_places: int | None
    model_names: tuple[str, ...]
    model_sources: tuple[ModelSource | None, ...]
    body: str
    frame: str | None
    tide_system: str | None
    gm: u.Quantity
    expansion_radius: u.Quantity
    degree: np.ndarray
    selected: np.ndarray
    individual_displayed: np.ndarray | None
    difference_displayed: np.ndarray | None
    left: u.Quantity | None
    right: u.Quantity | None
    difference: u.Quantity | None
    cumulative: u.Quantity | None
    left_power: np.ndarray
    right_power: np.ndarray | None
    difference_power: np.ndarray | None
    unresolved: tuple[str, ...]

    @classmethod
    def from_model(cls, model, *, complete, **convention):
        """Construct a chart for one model.

        Parameters
        ----------
        model : GravityModel
            Static field with explicitly complete coefficient support.
        complete : bool
            Caller assertion of complete retained support, must be True.
        **convention
            Dated display settings as specified in :meth:`from_pair`.
            Difference visibility does not apply to a single model.

        Returns
        -------
        SpectrumChart
            Unrounded curves; cumulative individual values when resolved.

        Examples
        --------
        >>> from datetime import date
        >>> from thegeodesy import u
        >>> from thegeodesy.numerics import Harmonics
        >>> from pygeoid.models import GravityModel
        >>> m = GravityModel(name="Synthetic", body="Earth", tide_system=None,
        ...     gm=8*u.m**3/u.s**2, radius=2*u.m,
        ...     coefficients=Harmonics([1, 0, 3], [0, 0, 4]))
        >>> c = SpectrumChart.from_model(m, complete=True,
        ...     as_of=date(2026, 1, 1), functional="variance",
        ...     degrees=(0, 1), individual_excluded=(), signal_basis="raw",
        ...     variance_mode="power", cumulative_mode="sum")
        >>> c.left.magnitude.tolist()
        [1.0, 25.0]
        >>> c.cumulative.magnitude.tolist()
        [1.0, 26.0]
        """
        return cls._build(model, None, complete=complete, **convention)

    @classmethod
    def from_pair(cls, left, right, *, complete, **convention):
        """Construct aligned individual and coefficient-difference charts.

        Parameters
        ----------
        left, right : GravityModel
            Models already aligned in GM, radius, body, frame, tide system
            and retained degree band; no alignment is inferred.
        complete : bool
            Caller assertion of complete coefficient support, must be True.
        as_of : datetime.date
            Date of the caller's display convention, not model epoch.
        functional : {'variance', 'geoid', 'gravity'}
            Selected chart quantity.
        degrees : iterable of int
            Selected degrees; output remains ordered over the whole band.
        individual_excluded, difference_excluded : iterable of int or None
            Explicit degrees hidden in each curve. Empty means none hidden;
            None leaves the respective visibility and cumulative unresolved.
        signal_basis : {'raw', 'normal-residual'} or None
            Basis of the individual curves. None leaves them unresolved.
        reference : str or None
            Caller-declared reference identifier; required for a normal
            residual or physical geoid/gravity curves.
        normal_zonals : mapping or None
            Dimensionless normal zonals in the common expansion reference.
            Required for normal-residual signals; no inferred zonals.
        evaluation_radius : pint.Quantity or None
            Exterior sphere radius, required for physical chart curves.
        normal_gravity : pint.Quantity or None
            Positive reference acceleration, required for geoid.
        variance_mode : {'power', 'amplitude'} or None
            Select degree power or its square root for variance charts.
        gravity_mode : {'radial', 'spherical-anomaly'} or None
            Gravity display formula, required for gravity charts.
        cumulative_mode : {'sum', 'quadrature'} or None
            Sum or root-sum-square of displayed difference amplitudes or
            powers (individual for a single model); no hidden contribution.
        decimal_places : int or None
            Declared decimal-place printing precision, retained as
            metadata only; no rounding is applied.

        Returns
        -------
        SpectrumChart
            Curves and masks, unrounded values, explicit unresolved
            settings and raw coefficient powers, including hidden degrees.
        """
        if not isinstance(right, GravityModel):
            raise TypeError("Expected a second GravityModel")
        return cls._build(left, right, complete=complete, **convention)

    @classmethod
    def _build(
        cls,
        left,
        right,
        *,
        complete,
        as_of,
        functional,
        degrees,
        individual_excluded=None,
        difference_excluded=None,
        signal_basis=None,
        reference=None,
        normal_zonals=None,
        evaluation_radius=None,
        normal_gravity=None,
        variance_mode=None,
        gravity_mode=None,
        cumulative_mode=None,
        decimal_places=None,
    ):
        if not isinstance(left, GravityModel) or complete is not True:
            raise ValueError("Explicit complete model support required")
        if left.source and any("omitted" in n.lower() for n in left.source.notes):
            raise ValueError("Omitted support")
        if type(as_of) is not date:
            raise ValueError("Expected a convention date")
        if functional not in ("variance", "geoid", "gravity"):
            raise ValueError("Unknown chart functional")
        for value, choices in (
            (signal_basis, ("raw", "normal-residual")),
            (variance_mode, ("power", "amplitude")),
            (gravity_mode, ("radial", "spherical-anomaly")),
            (cumulative_mode, ("sum", "quadrature")),
        ):
            if value is not None and value not in choices:
                raise ValueError("Unknown chart convention")
        if decimal_places is not None and (
            type(decimal_places) is not int or decimal_places < 0
        ):
            raise ValueError("Invalid printing precision")
        if reference is not None:
            _label(reference)
        if normal_zonals is not None and not isinstance(normal_zonals, Mapping):
            raise TypeError("Expected a mapping of normal zonals")
        if evaluation_radius is not None:
            evaluation_radius = _constant(evaluation_radius, u.m)
            if evaluation_radius < left.radius:
                raise ValueError("Expected an exterior scalar radius")
        if normal_gravity is not None:
            normal_gravity = _constant(normal_gravity, u.m / u.s**2)
        if right is None:
            a, b, diff = _degree_power(left), None, None
        else:
            a, b, _, diff, _ = _paired_power(left, right, complete=complete)
        degrees, _ = _chart_selection(left, degrees, ())
        selected = np.isin(a.degree, degrees)
        unresolved = []

        def required(value, label):
            if value is None:
                unresolved.append(label)
                return False
            return True

        def visible(excluded, label):
            if not required(excluded, label):
                return None
            _, omitted = _chart_selection(left, degrees, excluded)
            return selected & ~np.isin(a.degree, omitted)

        individual = visible(individual_excluded, "individual_excluded")
        difference = (
            visible(difference_excluded, "difference_excluded")
            if right is not None
            else None
        )
        signals_known = required(signal_basis, "signal_basis")
        if signal_basis == "normal-residual":
            signals_known &= required(normal_zonals, "normal_zonals")
        if functional != "variance":
            scale_known = required(evaluation_radius, "evaluation_radius")
            scale_known &= required(reference, "reference")
        else:
            scale_known = required(variance_mode, "variance_mode")
        if signal_basis == "normal-residual" and functional == "variance":
            signals_known &= required(reference, "reference")
        if functional == "geoid":
            scale_known &= required(normal_gravity, "normal_gravity")
        elif functional == "gravity":
            scale_known &= required(gravity_mode, "gravity_mode")
        cumulative_known = required(cumulative_mode, "cumulative_mode")
        required(decimal_places, "decimal_places")

        # Validate all supplied zonals, even when another convention is
        # unresolved. Preserve the original coefficient power separately.
        kwargs = dict(degrees=tuple(map(int, a.degree)), radius=None, excluded=())
        if normal_zonals is not None:
            _chart_series(left, normal_zonals, **kwargs)
            normal_zonals = {n: float(value) for n, value in normal_zonals.items()}
        zonals = normal_zonals if signal_basis == "normal-residual" else {}

        def curve(power):
            if functional == "variance":
                raw = power if variance_mode == "power" else np.sqrt(power)
                return raw * u.dimensionless
            _, p, g, _, _ = _physical_amplitude(
                left, evaluation_radius, a.degree, np.sqrt(power)
            )
            if functional == "geoid":
                with np.errstate(over="ignore", under="ignore"):
                    height = p / normal_gravity
                if not np.isfinite(height.magnitude).all() or np.any(
                    (p.magnitude != 0) & (height.magnitude == 0)
                ):
                    raise ValueError("Unrepresentable geoid amplitude")
                return height
            if gravity_mode == "spherical-anomaly":
                return g * (abs(a.degree - 1) / (a.degree + 1))
            return g

        av = bv = dv = total = None
        if signals_known and scale_known:
            av = curve(_chart_series(left, zonals, **kwargs)[3])
            if right is not None:
                bv = curve(_chart_series(right, zonals, **kwargs)[3])
        # The same normal field cancels in the coefficient difference,
        # even when individual normal-residual settings are unresolved.
        if right is not None and scale_known:
            dv = curve(diff)
        values, mask = (av, individual) if right is None else (dv, difference)
        if cumulative_known and values is not None and mask is not None:
            terms = np.where(mask, values.magnitude, 0)
            raw = (
                np.cumsum(terms)
                if cumulative_mode == "sum"
                else np.hypot.accumulate(terms)
            )
            if not np.isfinite(raw).all():
                raise ValueError("Unrepresentable cumulative chart")
            total = raw * values.units
        values = (
            a.degree,
            selected,
            individual,
            difference,
            av,
            bv,
            dv,
            total,
            a.power,
            None if b is None else b.power,
            diff,
        )
        return cls(
            as_of,
            functional,
            reference,
            None if normal_zonals is None else tuple(sorted(normal_zonals.items())),
            evaluation_radius,
            normal_gravity,
            signal_basis,
            variance_mode,
            gravity_mode,
            cumulative_mode,
            decimal_places,
            (left.name,) if right is None else (left.name, right.name),
            (left.source,) if right is None else (left.source, right.source),
            left.body,
            left.frame,
            left.tide_system,
            left.gm,
            left.radius,
            *map(_readonly, values),
            tuple(unresolved),
        )
