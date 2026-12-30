"""Harmonic reductions with a specified normal field."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u
from thegeodesy.geometry import geocentric_to_geodetic
from thegeodesy.gravity import (
    HarmonicField,
    LevelEllipsoid,
    harmonic_field,
    normal_gravity,
)
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics, harmonic_index

from pygeoid.models import GravityModel, ModelEvaluation, evaluate_model


@dataclass(frozen=True, slots=True, eq=False)
class HarmonicReduction:
    """Gravity model and reference field evaluated at the same points.

    The total includes rotation. The disturbing field contains the
    potential T (m²/s²) and its spherical gradient (m/s²). Normal gravity
    and all gravity differences are in m/s², positive down for scalar
    gravity. The height anomaly is in metres and deflections in radians.
    A band without degree zero has no absolute gravity disturbance.
    """

    total: ModelEvaluation
    reference: LevelEllipsoid
    reference_potential: u.Quantity
    disturbing: HarmonicField
    normal: u.Quantity
    north_deflection: u.Quantity
    east_deflection: u.Quantity

    @property
    def gravity_disturbance(self):
        """Gravity magnitude less normal gravity, or None for a high-pass band."""
        if self.total.model.first_degree:
            return None
        return self.total.harmonics.field.magnitude - self.normal

    @property
    def spherical_disturbance(self):
        """Inward radial derivative of the disturbing potential."""
        return -self.disturbing.outward

    @property
    def spherical_anomaly(self):
        """Spherical disturbance less twice the disturbing potential over radius."""
        return (
            self.spherical_disturbance
            - 2 * self.disturbing.potential / self.total.harmonics.radius
        )

    @property
    def height_anomaly(self):
        """First-order Bruns height including the selected potential offset."""
        offset = self.reference.surface_potential - self.reference_potential
        if self.total.model.first_degree:
            offset = 0 * offset
        return (self.disturbing.potential + offset) / self.normal

    @property
    def deflection(self):
        """Magnitude of the first-order vertical deflection."""
        return np.hypot(self.north_deflection, self.east_deflection)


def _residual(model, reference):
    c = model.coefficients.cosine.copy()
    scale = (reference.gm / model.gm).to_base_units().magnitude
    ratio = (reference.a / model.radius).to_base_units().magnitude
    if model.first_degree == 0:
        # Retain the difference of nearly equal gravitational parameters.
        if c[0] == 1:
            c[0] = ((model.gm - reference.gm) / model.gm).to_base_units().magnitude
        else:
            c[0] -= scale
    for n in range(2, min(model.degree, 10) + 1, 2):
        if n >= model.first_degree:
            c[harmonic_index(n, 0)] += (
                scale * ratio**n * reference.zonal(n) / np.sqrt(2 * n + 1)
            )
    return Harmonics(c, model.coefficients.sine)


def harmonic_reduction(
    model,
    latitude,
    longitude,
    radius,
    *,
    reference,
    reference_potential=None,
    block_size=64,
):
    r"""Reduce a static model against a specified rotating normal field.

    Parameters
    ----------
    model : pygeoid.models.GravityModel
        Model with conventions consistent with the reference field.
    latitude, longitude, radius : pint.Quantity
        Broadcastable geocentric latitude and east longitude in angular
        units, and positive radius in length units. At either pole
        longitude fixes the local meridian.
    reference : thegeodesy.gravity.LevelEllipsoid
        Normal field for the same body. Its rotation is used for both
        fields. No permanent tide or frame transformation is applied.
    reference_potential : pint.Quantity, optional
        Scalar datum potential W0 in m²/s², default normal surface U0.
        The datum offset applies only to the band containing degree zero.
    block_size : int, optional
        Maximum sites per summation block, default 64.

    Returns
    -------
    HarmonicReduction
        Nominal gravity, disturbing field and first-order functionals.
        Selecting a band restricts the linear functionals to that band.
        Only interpret absolute gravity for a complete model.

    Notes
    -----
    Subtract the normal monopole and even zonals through degree ten
    within the selected band, rescaled to the model GM and radius.
    Centrifugal terms cancel. Obtain geodetic latitude and height
    relative to the reference ellipsoid with
    `thegeodesy.geometry.geocentric_to_geodetic`. At high altitude this
    refines the inverse when the initial solution fails to reproduce
    the Cartesian position to round-off.

    The spherical disturbance and anomaly are
    :math:`-T_r` and :math:`-T_r-2T/r`. Use the closed normal gravity
    magnitude :math:`\gamma` at the physical point for Bruns' approximation
    :math:`(T+U_0-W_0)/\gamma`. Project the negative disturbing gradient
    onto geodetic north and east and divide by :math:`\gamma` for small
    deflection angles. These approximations assume a small disturbing
    field. See Barthelmes (2013), STR 09/02, and Jekeli (1999), Journal
    of Geodesy 73, 10–22.

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.models import GravityModel
    >>> from pygeoid.reductions import harmonic_reduction
    >>> from thegeodesy.gravity import GRS80
    >>> from thegeodesy.numerics import Harmonics
    >>> model = GravityModel(name="Test", body="Earth", tide_system=None,
    ...     gm=GRS80.gm, radius=GRS80.a, coefficients=Harmonics([1], [0]))
    >>> result = harmonic_reduction(model, 0*u.deg, 0*u.deg, GRS80.a,
    ...     reference=GRS80)
    >>> float(result.disturbing.potential.magnitude)
    0.0
    """
    if not isinstance(reference, LevelEllipsoid):
        raise TypeError("Expected a LevelEllipsoid")
    if not isinstance(model, GravityModel):
        raise TypeError("Expected GravityModel")
    if reference_potential is None:
        reference_potential = reference.surface_potential
    else:
        value = np.asarray(magnitude_in(reference_potential, u.m**2 / u.s**2))
        if (
            value.ndim
            or value.dtype.kind not in "iuf"
            or np.ma.is_masked(reference_potential.magnitude)
            or not np.isfinite(value)
        ):
            raise ValueError("Expected a finite scalar datum potential")
        reference_potential = float(value) * u.m**2 / u.s**2
    if reference.surface.body != model.body:
        raise ValueError("Different model and reference bodies")

    total = evaluate_model(
        model, latitude, longitude, radius, omega=reference.omega, block_size=block_size
    )
    locations = total.harmonics
    disturbing = harmonic_field(
        _residual(model, reference),
        locations.latitude,
        locations.longitude,
        locations.radius,
        gm=model.gm,
        reference_radius=model.radius,
        block_size=block_size,
    )

    site = geocentric_to_geodetic(
        locations.latitude,
        locations.longitude,
        locations.radius,
        ellipsoid=reference.surface,
    )
    gamma = normal_gravity(
        site.latitude, ellipsoidal_height=site.height, field=reference
    )
    tilt = site.tilt.m_as(u.rad)
    north = np.cos(tilt) * disturbing.north - np.sin(tilt) * disturbing.outward
    return HarmonicReduction(
        total,
        reference,
        reference_potential,
        disturbing,
        gamma,
        -north / gamma * u.rad,
        -disturbing.east / gamma * u.rad,
    )
