"""Evaluate a selected gravity model in its declared body-fixed frame."""

from dataclasses import dataclass, replace

import numpy as np
from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.gravity import GRS80, HarmonicEvaluation, evaluate_harmonics
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_index

from ._model import GravityModel


@dataclass(frozen=True, slots=True, eq=False)
class ModelEvaluation:
    """Retain a published model and its nominal harmonic evaluation.

    The model identifies the source, degree range and physical conventions.
    The shared harmonic result gives coordinates, potential (m²/s²),
    spherical and Cartesian acceleration (m/s²) and angular derivatives
    (m²/s² per radian). Rotation is included only when requested.
    """

    model: GravityModel
    harmonics: HarmonicEvaluation


def _coordinate(value, unit):
    data = magnitude_in(value, unit)
    if np.ma.is_masked(value.magnitude) or np.asarray(data).dtype.kind not in "iuf":
        raise ValueError("Expected unmasked real coordinates")
    return np.asarray(data, dtype=float)


def evaluate_model(model, latitude, longitude, radius, *, omega=None, block_size=64):
    """Evaluate one static model at specified directions and radii.

    Parameters
    ----------
    model : GravityModel
        Selected degree band. Supply coordinates in its body-fixed frame.
    latitude, longitude : pint.Quantity
        Geocentric latitude within [-90, 90] degrees and east longitude.
        Use angular units. At the poles longitude fixes the local meridian.
    radius : pint.Quantity
        Positive geocentric distance. All three coordinates broadcast
        together. Equal-length vectors specify paired sites.
    omega : pint.Quantity, optional
        Angular rate about the z axis. Omit for gravitational attraction
        alone. Supplying a rate adds centrifugal potential and acceleration.
    block_size : int, optional
        Maximum sites per harmonic summation block, default 64.

    Returns
    -------
    ModelEvaluation
        Selected model and its ``harmonics`` result in broadcast order.
        Evaluation uses the finite exterior series at each supplied
        radius, including below the expansion radius. This continuation
        can amplify errors.
        No tide, reference-field or error conversion is performed.

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.fields import GravityModel, evaluate_model
    >>> from thegeodesy.numerics import Harmonics
    >>> model = GravityModel(name="Test", body="Earth", tide_system=None,
    ...     gm=4.096e14*u.m**3/u.s**2, radius=6400*u.km,
    ...     coefficients=Harmonics([1], [0]))
    >>> result = evaluate_model(model, 0*u.deg, 0*u.deg, 6400*u.km)
    >>> float(result.harmonics.field.outward.m_as(u.m/u.s**2))
    -10.0
    """
    if not isinstance(model, GravityModel):
        raise TypeError("Expected GravityModel")
    harmonics = evaluate_harmonics(
        model.coefficients,
        latitude,
        longitude,
        radius,
        gm=model.gm,
        reference_radius=model.radius,
        omega=omega,
        block_size=block_size,
    )
    return ModelEvaluation(model, harmonics)


def convert_tide(model, target, *, amplitude, k20=0.30190):
    r"""Change a fully normalised Earth C20 between tide-free and zero-tide.

    Parameters
    ----------
    model : GravityModel
        Earth model with a declared tide convention and degree two retained.
    target : {'zero-tide', 'tide-free'}
        New permanent tide convention.
    amplitude : pint.Quantity
        Signed potential amplitude A'' multiplying fully normalised P20 at
        the GRS80 radius. For the conventional A' = -1.9444 m²/s² supply
        A'' = A'/sqrt(5). Supply the amplitude explicitly for reproducibility.
    k20 : float, optional
        Nominal positive degree-two Love number, default 0.30190.

    Returns
    -------
    GravityModel
        New coefficients and tide declaration, leaving the input unchanged.
        The amplitude and Love number are treated as exact. This operation
        does not transform station coordinates or the normal field.

    Notes
    -----
    For expansion radius R and GRS80 radius a, the zero-tide minus
    tide-free coefficient is :math:`k_{20} A'' R (R/a)^2 / GM`.
    See Mäkinen (2021), The permanent tide and the International
    Height Reference Frame IHRF, equation (29c).
    """
    target = tide_system(target)
    if (
        model.body != "Earth"
        or model.first_degree > 2
        or model.degree < 2
        or {target, model.tide_system} != {"zero-tide", "tide-free"}
    ):
        raise ValueError(
            "Require Earth C20 and distinct zero-tide and tide-free systems"
        )
    value = _coordinate(amplitude, u.m**2 / u.s**2)
    if value.ndim or not np.isfinite(value):
        raise ValueError("Expected a scalar potential amplitude")
    if (
        isinstance(k20, bool)
        or not isinstance(k20, float | int | np.floating)
        or not np.isfinite(k20)
        or k20 <= 0
    ):
        raise ValueError("Expected a positive finite Love number")
    r = model.radius.m_as(u.m)
    delta = (
        k20 * value * r / model.gm.m_as(u.m**3 / u.s**2) * (r / GRS80.a.m_as(u.m)) ** 2
    )
    c = model.coefficients.cosine.copy()
    c[harmonic_index(2, 0)] += delta if target == "zero-tide" else -delta
    return replace(
        model, tide_system=target, coefficients=Harmonics(c, model.coefficients.sine)
    )
