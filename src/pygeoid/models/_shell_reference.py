"""Sensitivity to a declared planetary spherical shell reference."""

from collections.abc import Mapping, Set
from math import pi
from typing import NamedTuple

import numpy as np
from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.metrology import magnitude_in
from thegeodesy.numerics import Harmonics

from ._density_field import _density_field
from ._evaluation import evaluate_model
from ._gravity import _ids
from ._model import GravityModel, _constant, _label


class _ShellCase(NamedTuple):
    label: str
    radius: u.Quantity
    mass: u.Quantity
    potential: u.Quantity
    inward: u.Quantity


class _ShellReferenceComparison(NamedTuple):
    model: GravityModel
    sites: FieldSites
    ids: tuple[str, ...]
    model_radius: u.Quantity
    shape_radius: u.Quantity
    density_source: str
    density: u.Quantity
    density_mean: u.Quantity
    thickness: u.Quantity
    gravitational_constant: u.Quantity
    missing: np.ndarray
    model_potential: u.Quantity
    model_inward: u.Quantity
    shells: tuple[_ShellCase, _ShellCase]
    mass_change: u.Quantity
    potential_change: u.Quantity
    inward_change: u.Quantity


def _shell_reference(
    model,
    sites,
    density,
    shells,
    *,
    density_unit,
    density_body,
    density_frame,
    density_source,
    normalisation,
    complete,
    tide_system,
    thickness,
    G,
    mask,
    block_size,
):
    """Compare two thin-shell radii at the same labelled planetary sites.

    Parameters
    ----------
    model : GravityModel
        Non-Earth background field, with declared expansion radius and GM.
        Its nominal gravitational potential and inward radial acceleration
        are retained separately from the shell terms.
    sites : FieldSites
        Exact fixed positions on the declared body and shape ellipsoid,
        with known frame and coordinate epochs.
    density : Harmonics
        Complete phase-free real 4pi angular volume-density or signed
        density-contrast coefficients, in density_unit. Use explicit
        zeros for known absent degrees.
    shells : sequence of (str, pint.Quantity)
        Two distinct identities and positive spherical shell reference
        radii, in the desired comparison order.
    density_body, density_frame, density_source : str
        Explicit compatible density field labels and source identity.
    density_unit : pint.Unit
        Unit convertible to kg/m³.
    normalisation : str
        Explicit "4pi" normalisation, with the stated phase convention.
    complete : bool
        True asserts complete supplied angular density support.
    tide_system : str or None
        Explicit matching model convention. None retains the model's
        unknown or undeclared non-Earth tide convention.
    thickness : pint.Quantity
        Common nonnegative scalar thin-shell thickness in length units.
    G : pint.Quantity
        Explicit positive gravitational constant in m³/(kg s²).
    mask : array-like of bool
        True omits a site, not its original identity.
    block_size : int
        Positive maximum harmonic block size.

    Returns
    -------
    _ShellReferenceComparison
        Model and fixed sites, separate harmonic and shape radii, labelled
        angular density samples and mean in kg/m³, background and each
        shell potential (m²/s²) and inward radial acceleration (m/s²),
        global signed shell masses (kg), and shell-two minus shell-one
        differences. Masked samples are NaN with a separate mask.

    Notes
    -----
    Hold the angular volume density and thickness fixed, changing only
    the spherical shell reference radius a. With surface density
    sigma = thickness * rho, the thin-shell mass is 4 pi a² sigma_00.
    The exterior degree-n potential has factor
    4 pi G a² (a/r)^n / ((2n+1) r) multiplying each surface-density
    coefficient. Encode these factors in an explicitly scaled temporary
    GravityModel with expansion radius a and the existing GM basis,
    which cancels in the evaluated shell potential. The existing paired
    field evaluator then supplies the potential and signed inward
    derivative. At fixed sites the degree-n difference scales with
    b**(n+2) - a**(n+2). Evaluating this factor relative to the larger
    radius retains small differences between nearly equal shells.
    This is not a mass-conserving relocation or finite-shell
    integration. Sites must be exterior to both ideal thin shells
    (surface equality uses the exterior limit). No spin, normal field,
    compensation, density normalisation change or inferred constants
    are added. The background is not automatically combined with the
    shell: it might already count some or all of that mass. Density and
    site errors are not inferred; uncertain coordinates are unsupported.
    Marginal background coefficient errors remain on the original model.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> shape = Ellipsoid("shape", "Synthetic", 1*u.m, 0)
    >>> p = Position([2,0,0]*u.m, shape, "F", Epoch(2451545, scale="tt"))
    >>> sites = FieldSites({"P": Site("P", p)})
    >>> m = GravityModel(name="background", body="Synthetic", frame="F",
    ...     tide_system=None, gm=8*u.m**3/u.s**2, radius=1.5*u.m,
    ...     coefficients=Harmonics([1], [0]))
    >>> result = _shell_reference(m, sites, Harmonics([1], [0]),
    ...     (("small", 1*u.m), ("large", 2*u.m)), density_unit=u.kg/u.m**3,
    ...     density_body="Synthetic", density_frame="F", density_source="test",
    ...     normalisation="4pi", complete=True, tide_system=None,
    ...     thickness=1*u.m, G=1*u.m**3/(u.kg*u.s**2), mask=[False],
    ...     block_size=1)
    >>> round(float(result.mass_change.m_as(u.kg)), 6)
    37.699112
    >>> result.model_potential.m_as(u.m**2/u.s**2).tolist()
    [4.0]
    """
    if (
        not isinstance(model, GravityModel)
        or not isinstance(sites, FieldSites)
        or model.body.casefold() == "earth"
        or model.frame is None
        or (model.body, model.frame) != (sites.body, sites.frame)
        or (density_body, density_frame) != (sites.body, sites.frame)
        or tide_system != model.tide_system
        or normalisation != "4pi"
        or complete is not True
        or not isinstance(density, Harmonics)
        or density.degree > 2190
        or model.degree > 2190
        or type(block_size) is not int
        or block_size < 1
    ):
        raise ValueError("Incompatible planetary shell conventions or support")
    _label(density_source)
    if sites.xyz.responses:
        raise NotImplementedError("Require exact shell evaluation positions")
    if isinstance(shells, (str, bytes, Mapping, Set)):
        raise ValueError("Expected ordered shell declarations")
    shells = tuple(shells)
    if len(shells) != 2:
        raise ValueError("Expected exactly two labelled shell radii")
    names = _ids(tuple(key for key, _ in shells))
    radii = tuple(_constant(a, u.m) for _, a in shells)
    gravity = _constant(G, u.m**3 / (u.kg * u.s**2))
    h = magnitude_in(thickness, u.m)
    if (
        np.ma.is_masked(h)
        or np.ndim(h)
        or np.asarray(h).dtype.kind not in "fiu"
        or not np.isfinite(float(h))
        or h < 0
    ):
        raise ValueError("Expected finite nonnegative scalar shell thickness")
    h = float(h)
    if not isinstance(density_unit, u.Unit):
        raise TypeError("Expected a density coefficient unit")
    scale = float(magnitude_in(1 * density_unit, u.kg / u.m**3))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected finite positive density unit scale")
    missing = np.asarray(mask)
    if (
        np.ma.is_masked(mask)
        or missing.dtype != bool
        or missing.shape != (len(sites.ids),)
    ):
        raise ValueError("Expected aligned explicit site mask")
    active = ~missing
    positions = [site.position for site in sites.points.values()]
    spherical = [p.spherical for p in positions]
    lat = np.array([p.latitude.nominal.m_as(u.rad) for p in spherical]) * u.rad
    lon = np.array([p.longitude.nominal.m_as(u.rad) for p in spherical]) * u.rad
    r = sites.radii.nominal.m_as(u.m)
    if not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Invalid geocentric evaluation radii")
    if np.any(r[active] < max(a.magnitude for a in radii)):
        raise ValueError("Require exterior evaluation for both thin shells")
    _, rho, _, _, _, _, mean = _density_field(
        density,
        lat,
        lon,
        density_unit=density_unit,
        radius=radii[0],
        body=density_body,
        frame=density_frame,
        ids=sites.ids,
        mask=missing,
        block_size=block_size,
    )
    potential_unit = u.m**2 / u.s**2
    acceleration_unit = u.m / u.s**2

    def evaluate(field):
        potential = np.full(len(r), np.nan)
        inward = potential.copy()
        if active.any():
            result = evaluate_model(
                field, lat[active], lon[active], r[active] * u.m, block_size=block_size
            ).harmonics.field
            potential[active] = result.potential.m_as(potential_unit)
            inward[active] = -result.outward.m_as(acceleration_unit)
            if (
                not np.isfinite(potential[active]).all()
                or not np.isfinite(inward[active]).all()
            ):
                raise ValueError("Unrepresentable shell or background field")
        return potential * potential_unit, inward * acceleration_unit

    model_potential, model_inward = evaluate(model)
    n = np.repeat(np.arange(density.degree + 1), np.arange(1, density.degree + 2))
    mean_rho = float(mean.m_as(u.kg / u.m**3))
    if not np.isfinite(mean_rho) or (density.cosine[0] != 0 and mean_rho == 0):
        raise ValueError("Unrepresentable spherical mean density")

    def evaluate_shell(label, radius, multiplier):
        a = radius.magnitude
        with np.errstate(over="raise", invalid="raise"):
            mass = 4 * pi * a * a * h * mean_rho
            factor = 4 * pi * gravity.magnitude * a * a * h * scale / model.gm.magnitude
            weight = factor / (2 * n + 1) * multiplier
            c, s = density.cosine * weight, density.sine * weight
        if (
            not np.isfinite(mass)
            or (h > 0 and mean_rho != 0 and mass == 0)
            or not np.isfinite(c).all()
            or not np.isfinite(s).all()
            or (h > 0 and np.any((density.cosine != 0) & (c == 0)))
            or (h > 0 and np.any((density.sine != 0) & (s == 0)))
        ):
            raise ValueError("Unrepresentable thin-shell mass or coefficients")
        shell = GravityModel(
            name=label,
            body=model.body,
            frame=model.frame,
            tide_system=model.tide_system,
            gm=model.gm,
            radius=radius,
            coefficients=Harmonics(c, s),
        )
        p, g = evaluate(shell)
        return _ShellCase(label, radius, mass * u.kg, p, g)

    cases = tuple(
        evaluate_shell(label, radius, 1.0)
        for label, radius in zip(names, radii, strict=True)
    )

    a, b = (radius.magnitude for radius in radii)
    # Difference the areas before multiplying the common density and
    # thickness, to retain sensitivity when radii are close.
    with np.errstate(over="raise", invalid="raise"):
        change = 4 * pi * (b - a) * (b + a) * h * mean_rho
    if a == b or h == 0:
        p_change = cases[1].potential - cases[0].potential
        g_change = cases[1].inward - cases[0].inward
    else:
        # At fixed sites each degree scales as radius**(n+2). Form
        # the difference at the larger radius without subtracting fields.
        # At an extreme radius ratio the smaller power rounds to zero.
        outer = int(b > a)
        relative = abs(b - a) / max(a, b)
        with np.errstate(divide="ignore", under="ignore"):
            factor = -np.expm1((n + 2) * np.log1p(-relative))
        difference = evaluate_shell(
            names[outer], radii[outer], factor if b > a else -factor
        )
        p_change, g_change = difference.potential, difference.inward
    if (
        not np.isfinite(change)
        or (h > 0 and mean_rho != 0 and a != b and change == 0)
        or not np.isfinite(p_change.magnitude[active]).all()
        or not np.isfinite(g_change.magnitude[active]).all()
    ):
        raise ValueError("Unrepresentable shell-reference difference")
    return _ShellReferenceComparison(
        model,
        sites,
        sites.ids,
        model.radius,
        positions[0].ellipsoid.semi_major_axis,
        density_source,
        rho,
        mean,
        h * u.m,
        gravity,
        missing.copy(),
        model_potential,
        model_inward,
        cases,
        change * u.kg,
        p_change,
        g_change,
    )
