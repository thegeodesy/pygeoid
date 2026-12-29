"""Static field samples at prescribed heights along a surface route."""

from dataclasses import dataclass

from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import GeodesicPath, PathSamples, paired_sites
from thegeodesy.gravity import HarmonicSamples, sample_harmonics
from thegeodesy.metrology import Quantity

from ._model import GravityModel


@dataclass(frozen=True, slots=True, eq=False)
class GravityProfile:
    """A model and its predictions in distance request order.

    The path defines the reference surface. The samples contain distance
    in metres and geodetic angles in radians. The sites retain the dated
    positions with height uncertainty. The harmonics contain potential
    in m²/s², Cartesian gradient, signed inward radial acceleration and
    gravity magnitude in m/s². A supplied angular rate is in rad/s.
    """

    model: GravityModel
    path: GeodesicPath
    samples: PathSamples
    sites: FieldSites
    harmonics: HarmonicSamples
    omega: u.Quantity | None


def gravity_profile(
    model,
    path,
    distance,
    *,
    height,
    frame,
    epoch,
    ids=None,
    omega=None,
    coefficient_modes=(),
    block_size=64,
):
    """Evaluate a gravity model along an ordered surface route.

    Parameters
    ----------
    model : GravityModel
        Static exterior model. Use the same body and coordinate frame as
        the route. No reference field is added or subtracted.
    path : thegeodesy.geometry.GeodesicPath
        Shortest geodesic legs on a specified reference ellipsoid.
    distance : pint.Quantity
        Nonempty vector of exact surface lengths measured from the first
        waypoint, between zero and the path length. Order and repetitions
        are preserved.
    height : pint.Quantity or thegeodesy.metrology.Quantity
        Signed ellipsoidal height along the normal at each sample, in
        length units. Supply a vector matching distance or one common
        scalar. Reuse a measurement to preserve its shared uncertainty.
    frame : str
        Body-fixed frame of both the model and the coordinates. If the
        model omits a frame, this is the caller's explicit assumption.
    epoch : thegeodesy.referencing.Epoch
        Scalar coordinate epoch of the profile. No motion is inferred.
    ids : iterable of str, optional
        Distinct evaluation IDs in request order. Defaults to consecutive
        strings starting at '1'.
    omega : pint.Quantity, optional
        Exact non-negative angular rate about the z axis. Supply it to
        add the centrifugal potential and acceleration once.
    coefficient_modes : iterable of pairs, optional
        Harmonic perturbations and zero-mean dimensionless measurements,
        as for thegeodesy.gravity.sample_harmonics.
    block_size : int, optional
        Maximum number of sites per synthesis block, default 64.

    Returns
    -------
    GravityProfile
        Paired positions and field predictions with signed responses.

    Raises
    ------
    TypeError, ValueError
        For incompatible inputs, invalid distances, repeated identifiers
        or a zero acceleration with undefined magnitude derivative.

    Notes
    -----
    Distances refer to the ellipsoid. Evaluate at the Cartesian positions
    obtained from geodetic angles and heights, including below the model
    radius where continuation can amplify errors. The model constants
    are exact. Published coefficient errors imply no covariance by default.

    Examples
    --------
    >>> from pygeoid import u
    >>> from pygeoid.models import GravityModel, gravity_profile
    >>> from thegeodesy.geometry import Ellipsoid, GeodesicPath
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing import Epoch
    >>> surface=Ellipsoid("s","Earth",6400*u.km,0)
    >>> path=GeodesicPath([0,0]*u.deg,[0,90]*u.deg,ellipsoid=surface)
    >>> model=GravityModel(name="test",body="Earth",coefficients=Harmonics([1],[0]),
    ...     gm=4.096e14*u.m**3/u.s**2,radius=6400*u.km,tide_system=None,frame="F")
    >>> profile=gravity_profile(model,path,[0,10]*u.km,height=0*u.m,
    ...     frame="F",epoch=Epoch(2451545,scale="tt"))
    >>> profile.harmonics.magnitude.values.nominal.magnitude.round(6).tolist()
    [10.0, 10.0]
    """
    if not isinstance(model, GravityModel) or not isinstance(path, GeodesicPath):
        raise TypeError("Supply a GravityModel and a GeodesicPath")
    if model.body != path.ellipsoid.body or (
        model.frame is not None and model.frame != frame
    ):
        raise ValueError("Match the model body and frame")
    samples = path.sample(distance)
    if samples.distance.ndim != 1:
        raise ValueError("Supply a vector of distances")
    n = samples.distance.size
    if ids is None:
        ids = tuple(str(i + 1) for i in range(n))

    if isinstance(height, u.Quantity):
        height = Quantity.exact(height)
    if not isinstance(height, Quantity):
        raise TypeError("Supply heights with length units")
    if not height.nominal.shape:
        height = Quantity.stack([height] * n)

    points = paired_sites(
        ids,
        samples.latitude,
        samples.longitude,
        height,
        ellipsoid=path.ellipsoid,
        frame=frame,
        epoch=epoch,
    )
    sites = FieldSites({p.id: p for p in points})
    if len(sites.ids) != n:
        raise ValueError("Supply distinct evaluation IDs")

    harmonics = sample_harmonics(
        model.coefficients,
        sites,
        body=model.body,
        gm=model.gm,
        reference_radius=model.radius,
        omega=omega,
        coefficient_modes=coefficient_modes,
        block_size=block_size,
    )
    rate = None if omega is None else omega.to(u.rad / u.s).copy()
    return GravityProfile(model, path, samples, sites, harmonics, rate)
