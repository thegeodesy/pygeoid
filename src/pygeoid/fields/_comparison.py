"""Static gravity predictions at the physical supports of survey rows."""

from dataclasses import dataclass

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.gravity import GravityObservables, harmonic_observables
from thegeodesy.metrology import Quantity

from ._gravity import GravityObservations
from ._model import GravityModel


@dataclass(frozen=True, slots=True, eq=False)
class GravityComparison:
    """Modelled gravity and observed minus modelled residuals.

    The `field` holds the rotating model at each point in `data.sites`
    order, with potential in m²/s² and accelerations in m/s². `samples`
    holds the corresponding magnitudes in µGal. `prediction` and
    `residuals` are in µGal in observation order. Their signed responses
    retain the same sources as the field and the original observations.
    """

    data: GravityObservations
    model: GravityModel
    omega: u.Quantity
    field: GravityObservables
    samples: ObservationVector
    prediction: ObservationVector
    residuals: ObservationVector


def compare_gravity(
    data,
    model,
    *,
    omega,
    correction_basis,
    gm=None,
    coefficient_modes=(),
    block_size=64,
):
    r"""Compare a static rotating gravity model with reduced measurements.

    Parameters
    ----------
    data : GravityObservations
        Downward gravity magnitudes including centrifugal acceleration.
        Each sample must already refer to its dated observation position.
    model : GravityModel
        Full model with a positive monopole, same central body, declared
        frame and permanent tide system as the survey.
    omega : pint.Quantity
        Exact non-negative angular rate about the model z axis in rad/s.
        Supply zero explicitly for a non-rotating body.
    correction_basis : str
        Identifier of the physical corrections represented by the model.
        It must agree with the observations. Verify the underlying
        reductions independently. No correction is applied here.
    gm : thegeodesy.metrology.Quantity, optional
        Scalar measured gravitational parameter with the same nominal
        value in m³/s² as the model. The model GM is exact if omitted.
    coefficient_modes : iterable of pairs, optional
        Each pair supplies a dimensionless `Harmonics` perturbation and
        a zero-mean scalar dimensionless measurement. Its signed responses
        may share sources with coordinates, GM or measured gravity.
    block_size : int, optional
        Maximum sites per synthesis block, default 64.

    Returns
    -------
    GravityComparison
        Predictions for absolute measurements, directed differences
        and weighted means, with residuals in the same order.

    Raises
    ------
    ValueError
        For incompatible declarations, a missing monopole, invalid
        physical parameters or an undefined magnitude derivative.

    Notes
    -----
    With gravitational potential V, compute the plumb-line magnitude
    :math:`g=|\nabla V+\omega^2(x,y,0)|` at each site. The residual
    is :math:`y-A g` for the signed observation operator A. This keeps
    the contribution of horizontal acceleration to the magnitude.
    The field is static across epochs. There is no motion, atmosphere,
    tide or reference frame adjustment.

    Uncertainty is conditional on the supplied inputs. Propagate only
    the specified first-order effects, including unresolved sources.
    Published coefficient standard errors alone do not define a joint
    covariance and are never assigned independent sources automatically.

    Examples
    --------
    >>> from thegeodesy.fields import FieldSites
    >>> from pygeoid.fields import (GravityModel, GravityObservations,
    ...     GravityRow, compare_gravity)
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.numerics import Harmonics
    >>> from thegeodesy.referencing import Epoch
    >>> surface = Ellipsoid("sphere","Earth",6400*u.km,0)
    >>> p = Position([6400,0,0]*u.km, surface, "F", Epoch(2451545,scale="tt"))
    >>> sites = FieldSites({"A": Site("mark",p)})
    >>> obs = ObservationVector(["a"],Quantity([1e9+3]*u.uGal,uncertainty=1))
    >>> rows = {"a": GravityRow("absolute",("A",),(1,),("visit",))}
    >>> data = GravityObservations(sites,obs,rows,"zero-tide","static",
    ...     observable="gravity-magnitude")
    >>> model = GravityModel(name="test",body="Earth",frame="F",
    ...     tide_system="zero-tide",gm=4.096e14*u.m**3/u.s**2,radius=6400*u.km,
    ...     coefficients=Harmonics([1],[0]))
    >>> result = compare_gravity(data,model,omega=0*u.rad/u.s,
    ...     correction_basis="static")
    >>> result.residuals.values.nominal.m_as(u.uGal).round(5).tolist()
    [3.0]
    """
    if not isinstance(data, GravityObservations) or not isinstance(model, GravityModel):
        raise TypeError("Supply gravity observations and a gravity model")
    if data.observable != "gravity-magnitude":
        raise ValueError("Declare the rotating gravity magnitude observable")
    if model.first_degree or model.coefficients.cosine[0] <= 0:
        raise ValueError("Comparison requires a positive monopole")
    if model.body != data.sites.body or model.frame != data.sites.frame:
        raise ValueError("Model and observations require the same body and frame")
    if model.tide_system != data.tide_system:
        raise ValueError("Model and observations require the same tide system")
    if (
        not isinstance(correction_basis, str)
        or correction_basis != data.correction_basis
    ):
        raise ValueError("Incompatible correction basis")
    if omega is None:
        raise ValueError("Supply the rotation rate explicitly")
    if gm is None:
        gm = model.gm
    elif not isinstance(gm, Quantity) or gm.nominal.shape or gm.nominal != model.gm:
        raise ValueError("Expected a scalar measurement of the model GM")

    xyz = Quantity.stack(
        site.position.xyz[i] for site in data.sites.points.values() for i in range(3)
    )
    field = harmonic_observables(
        model.coefficients,
        xyz,
        gm=gm,
        reference_radius=model.radius,
        omega=omega,
        coefficient_modes=coefficient_modes,
        block_size=block_size,
    )
    samples = ObservationVector(data.sites.ids, field.magnitude.to(u.uGal))
    prediction = data.operator.apply(samples)
    obs = data.observations
    residuals = ObservationVector(obs.ids, obs.values - prediction.values)
    return GravityComparison(data, model, omega, field, samples, prediction, residuals)
