"""Evaluate a selected gravity model in its declared body-fixed frame."""

from dataclasses import dataclass, replace

import numpy as np
from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.gravity import GRS80, HarmonicField, harmonic_field, spherical_frame
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_index

from ._model import GravityModel


@dataclass(frozen=True, slots=True, eq=False)
class ModelEvaluation:
    """Potential and acceleration at the supplied geocentric coordinates.

    The returned ``field`` has potential in m²/s² and outward radial,
    north and east acceleration in m/s². Its magnitude includes rotation
    only when ``omega`` was given. The model preserves the degree limits
    and input conventions. The evaluation is nominal.
    """

    model: GravityModel
    latitude: u.Quantity
    longitude: u.Quantity
    radius: u.Quantity
    omega: u.Quantity | None
    field: HarmonicField

    @property
    def cartesian(self):
        """Body-fixed acceleration in m/s² with x, y, z on the last axis."""
        frame = spherical_frame(self.latitude, self.longitude)
        unit = u.m / u.s**2
        local = np.stack([v.m_as(unit) for v in self.field[1:]], axis=-1)
        return np.einsum("...ji,...j->...i", frame, local) * unit

    @property
    def latitude_derivative(self):
        """Potential derivative along the supplied meridian in m²/s² per radian."""
        return self.radius * self.field.north / u.rad

    @property
    def longitude_derivative(self):
        """Potential derivative in m²/s² per radian, zero on the rotation axis."""
        phi = self.latitude.m_as(u.rad)
        c = np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
        return self.radius * self.field.east * c / u.rad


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
        Field and coordinates in broadcast order. Evaluation uses the
        finite exterior series at each supplied radius, including below
        the expansion radius. This continuation can amplify errors.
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
    >>> float(result.field.outward.m_as(u.m/u.s**2))
    -10.0
    """
    if not isinstance(model, GravityModel):
        raise TypeError("Expected GravityModel")
    phi, lam, r = np.broadcast_arrays(
        _coordinate(latitude, u.rad),
        _coordinate(longitude, u.rad),
        _coordinate(radius, u.m),
    )
    angles = (phi * u.rad, lam * u.rad, r * u.m)
    value = harmonic_field(
        model.coefficients,
        *angles,
        gm=model.gm,
        reference_radius=model.radius,
        omega=omega,
        block_size=block_size,
    )
    return ModelEvaluation(model, *angles, omega, value)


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
