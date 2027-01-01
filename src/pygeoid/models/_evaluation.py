"""Evaluate a selected gravity model in its declared body-fixed frame."""

from dataclasses import dataclass, replace

from thegeodesy.conventions import tide_system
from thegeodesy.earth import tide_c20
from thegeodesy.gravity import HarmonicEvaluation, evaluate_harmonics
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
    >>> from pygeoid.models import GravityModel, evaluate_model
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

    Raises
    ------
    TypeError, ValueError
        If the model lacks an Earth C20 term, the source and target are
        not distinct supported systems or the parameters are invalid.

    Notes
    -----
    For expansion radius R and GRS80 radius a, the zero-tide minus
    tide-free coefficient is :math:`k_{20} A'' R (R/a)^2 / GM`.
    Use the expansion radius from the original tide processing.
    Convert before rescaling the model to a comparison radius [1]_.

    References
    ----------
    .. [1] Mäkinen, J. (2021). The permanent tide and the International
       Height Reference Frame IHRF. Journal of Geodesy 95, 106,
       section 2.4.2, equations (27)–(30).
       https://doi.org/10.1007/s00190-021-01541-5
    """
    if not isinstance(model, GravityModel):
        raise TypeError("Expected GravityModel")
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
    delta = tide_c20(
        gm=model.gm, reference_radius=model.radius, amplitude=amplitude, k20=k20
    )
    c = model.coefficients.cosine.copy()
    c[harmonic_index(2, 0)] += delta if target == "zero-tide" else -delta
    return replace(
        model, tide_system=target, coefficients=Harmonics(c, model.coefficients.sine)
    )
